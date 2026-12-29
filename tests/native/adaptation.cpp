#include "checks.hpp"

void check_adaptation() {
    Character g("g", {}, true, 4, Profile{});
    Experience e{.time = 1, .label = "bell", .danger = .5, .weight = .5, .adaptation_id = 1};
    const auto original = g.save();
    rejects([&] { g.respond(e); });
    check(g.save() == original);
    g.set_adaptation(true);
    check(g.respond(e).appraisal.danger == .5);
    auto saved = g.save();
    check(saved.starts_with("SC05") && g.adaptation_at("bell", 2).pending_id == 1);
    rejects([&] { g.respond(e); });
    rejects([&] { g.resolve_adaptation(1, 0, true); });
    rejects([&] { g.resolve_adaptation(1, NAN, true); });
    rejects([&] { g.resolve_adaptation(2, 1, true); });
    rejects([&] { g.adaptation_at("", 1); });
    rejects([&] { g.adaptation_at("bell", 1, INFINITY); });
    e.adaptation_id = 2;
    e.consequence = 1;
    rejects([&] { g.respond(e); });
    check(g.save() == saved);
    // The tail holds the update time, signed response, pending weight, ID and count
    for (auto [offset, value] :
         std::vector<std::pair<size_t, uint64_t>>{{48, std::bit_cast<uint64_t>(2.)},
                                                  {40, std::bit_cast<uint64_t>(.1)},
                                                  {32, 0},
                                                  {32, std::bit_cast<uint64_t>(.25)},
                                                  {24, 2},
                                                  {16, 1},
                                                  {60, 33},
                                                  {84, std::bit_cast<uint64_t>(2.)}}) {
        auto bad = saved;
        set_number(bad, bad.size() - offset, value);
        rejects([&] { Character::restore(bad); });
    }
    auto restored = Character::restore(saved);
    for (auto p : {&g, &restored}) {
        p->resolve_adaptation(1, 2, true);
        rejects([&] { p->resolve_adaptation(1, 2, false); });
        auto a = p->adaptation_at("bell", 3602);
        check(a.tendency == .0625 && a.retention == .5 && a.observations == 1 && !a.pending_id);
        check(p->adaptation_at("bell", 2, 1).effective == 1);
        check(p->adaptation_at("gate", 2).contribution() == 0);
        p->set_adaptation(false);
        check(p->adaptation_at("bell", 2).contribution() == 0);
        *p = Character::restore(p->save());
        p->set_adaptation(true);
        check(p->respond({2, "bell", 0, 0}, false).appraisal.danger == .0625);
        check(p->expectation("bell").observations == 0);
    }
    check(g.save() == restored.save());
    for (uint64_t i = 2; i <= 34; ++i)
        g.observe({.time = 3, .label = std::to_string(i), .adaptation_id = i});
    rejects([&] { g.resolve_adaptation(2, 3, true); });
    check(!g.adaptation_at("bell", 3).observations);
    g.resolve_adaptation(3, 3, true);
    g.reset_adaptation("3");
    check(!g.adaptation_at("3", 3).observations);
    g.reset_adaptation();
    rejects([&] { g.resolve_adaptation(34, 3, false); });
    e.consequence.reset();
    e.time = 4;
    e.adaptation_id = (1ULL << 53);
    rejects([&] { g.observe(e); });
    --e.adaptation_id;
    g.observe(e);
    g.resolve_adaptation(e.adaptation_id, 4, false);
    check(Character::restore(g.save()).save() == g.save());
}

void check_feedback_timing() {
    Character a("g", {}, true, 1), b("g", {}, true, 1);
    a.set_adaptation(true);
    b.set_adaptation(true);
    Experience e{.time = 0, .label = "bell", .valence = -1, .danger = .25, .adaptation_id = 1};
    b.respond(e);
    b.resolve_adaptation(1, 0, true);
    e.outcome = true;
    a.respond(e);
    auto first = a.respond({0, "bell", 0, 0});
    auto second = b.respond({0, "bell", 0, 0});
    check(first.appraisal.remembered_adversity > 0 &&
          first.appraisal.remembered_adversity == second.appraisal.remembered_adversity);

    Character pending("g");
    pending.set_adaptation(true);
    pending.observe({.time = 3600, .label = "bell", .outcome = true, .adaptation_id = 1});
    pending.observe({.time = 7200, .label = "bell", .adaptation_id = 2});
    check(Character::restore(pending.save()).adaptation_at("bell", 7200).tendency == .125);
    for (auto [offset, value] :
         std::vector<std::pair<size_t, double>>{{16, 0.}, {16, 5000.}, {16, 7200.}, {48, -.25}}) {
        auto altered = pending.save();
        set_number(altered, altered.size() - offset, std::bit_cast<uint64_t>(value));
        rejects([&] { Character::restore(altered); });
    }

    for (uint64_t i = 1; i <= 25000; ++i)
        a.observe({.time = i * 1e-10, .label = "bell", .adaptation_id = i + 1});
    a.observe({.time = 1800, .label = "bell", .adaptation_id = 25002});
    auto snapshot = a.save();
    auto bad = snapshot;
    set_number(bad, bad.size() - 16, std::bit_cast<uint64_t>(1801.));
    rejects([&] { Character::restore(bad); });
    auto copy = Character::restore(snapshot);
    for (auto actor : {&a, &copy}) {
        auto x = actor->adaptation_at("bell", 3600);
        check(x.retention == .5 && x.tendency == .125 && x.pending_id == 25002);
        actor->resolve_adaptation(25002, 3600, false);
        check(actor->adaptation_at("bell", 3600).tendency == -.15625);
        actor->set_adaptation(false);
        auto saved = actor->save();
        rejects([&] { actor->respond({3599, "bell", 0, 0}); });
        check(actor->save() == saved);
        actor->respond({3600, "bell", 0, 0});
    }
    check(a.save() == copy.save());

    b.observe({.time = 1, .label = "bell", .outcome = true, .adaptation_id = 2});
    bad = b.save();
    set_number(bad, bad.size() - 40, std::bit_cast<uint64_t>(-.4));
    rejects([&] { Character::restore(bad); });
}
