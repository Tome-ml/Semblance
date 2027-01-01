#include "bindings.hpp"
#include <algorithm>
#include <cstring>

namespace godot {
using namespace binding;
namespace {
template <class F>
auto checked(String &error, const char *operation, F run) noexcept -> decltype(run()) {
    error = String();
    try {
        return run();
    } catch (const std::exception &e) {
        error = String(operation) + ": " + String::utf8(e.what());
    } catch (...) {
        error = String(operation) + ": unexpected runtime failure";
    }
    return {};
}

PackedByteArray bytes(const std::string &data) {
    PackedByteArray result;
    if (result.resize(data.size()) != OK)
        throw std::bad_alloc();
    std::memcpy(result.ptrw(), data.data(), data.size());
    return result;
}

template <class Pointer> bool restore_state(const Variant &data, Pointer &target) {
    using T = typename Pointer::element_type;
    if (data.get_type() != Variant::PACKED_BYTE_ARRAY)
        throw std::invalid_argument("Expected a PackedByteArray snapshot");
    const PackedByteArray snapshot = data;
    if (snapshot.is_empty())
        throw std::invalid_argument("Empty snapshot");
    std::string_view view(reinterpret_cast<const char *>(snapshot.ptr()), snapshot.size());
    target = std::make_unique<T>(T::restore(view));
    return true;
}

std::vector<std::string> choices(const Variant &v) {
    const Array items =
        v.get_type() == Variant::PACKED_STRING_ARRAY ? Array(v) : array(v, "choices");
    std::vector<std::string> result;
    result.reserve(items.size());
    for (const Variant &choice : items)
        result.push_back(text(choice, "choice", true));
    return result;
}

sim::NamedValues named_values(const Variant &values) {
    const auto data = dictionary(values);
    sim::NamedValues result;
    result.reserve(data.size());
    for (const Variant &key : data.keys())
        result.emplace_back(text(key, "name", true), number(data[key], "value"));
    return result;
}

sim::Agent::Bounds bounds(const Variant &limits) {
    const auto data = dictionary(limits);
    sim::Agent::Bounds result;
    for (const Variant &key : data.keys()) {
        const Array range = array(data[key], "bounds");
        if (range.size() != 2)
            throw std::invalid_argument("Supply [minimum, maximum] for each bound");
        if (!result
                 .try_emplace(text(key, "name", true), number(range[0], "minimum"),
                              number(range[1], "maximum"))
                 .second)
            throw std::invalid_argument("Duplicate bound");
    }
    return result;
}

sim::Experience event_data(const Variant &event) {
    const auto d = input(event, {"time", "label", "valence", "arousal", "outcome", "control",
                                 "uncertainty", "danger", "weight", "stimulus", "consequence",
                                 "location", "other_id", "adaptation_id"});
    sim::Experience e{number(d.get("time", {}), "time"), text(d.get("label", {}), "label"),
                      number(d.get("valence", 0), "valence"),
                      number(d.get("arousal", 0), "arousal")};
    if (d.get("outcome", {}).get_type() != Variant::NIL)
        e.outcome = flag(d["outcome"], "outcome");
    e.control = number(d.get("control", e.control), "control");
    e.uncertainty = number(d.get("uncertainty", e.uncertainty), "uncertainty");
    e.danger = number(d.get("danger", e.danger), "danger");
    e.weight = number(d.get("weight", e.weight), "weight");
    e.stimulus = optional(d.get("stimulus", {}), "stimulus");
    e.consequence = optional(d.get("consequence", {}), "consequence");
    e.location = text(d.get("location", ""), "location", true);
    e.other_id = text(d.get("other_id", ""), "other_id", true);
    e.adaptation_id = integer(d.get("adaptation_id", 0), "adaptation_id");
    return e;
}

std::vector<sim::Action> candidates(const Variant &actions) {
    const Array items = array(actions, "actions");
    std::vector<sim::Action> result;
    result.reserve(items.size());
    for (const Variant &item : items)
        result.push_back(object<SemblanceAction>(item).action());
    return result;
}

const sim::OutcomeLearner *optional_learner(const Dictionary &options) {
    if (!options.has("learner"))
        return nullptr;
    return &object<SemblanceOutcomeLearner>(options["learner"]).learner();
}

sim::ActionEvaluation evaluate(const sim::Character &character, const Variant &decision,
                               const std::vector<sim::Action> &actions, const Variant &options,
                               bool best_only = false) {
    const auto d = input(decision, {"appraisal", "emotion", "self_preservation", "cooperation",
                                    "hesitation", "avoidance", "withdrawal", "initiative"});
    auto tendency = [&](const char *key) { return number(d.get(key, {}), key); };
    sim::Decision state{{},
                        {},
                        tendency("self_preservation"),
                        tendency("cooperation"),
                        tendency("hesitation"),
                        tendency("avoidance"),
                        tendency("withdrawal"),
                        tendency("initiative")};
    const auto opts = input(options, {"learner", "context", "influence", "explain", "other_id"});
    const auto *learner = optional_learner(opts);
    std::optional<std::string> target;
    if (opts.has("other_id"))
        target = text(opts["other_id"], "other_id");
    return character.evaluate_actions(
        state, actions, learner, text(opts.get("context", ""), "context", true),
        number(opts.get("influence", 0), "influence"),
        flag(opts.get("explain", false), "explain") && !best_only, target);
}
} // namespace

sim::Preferences &SemblancePreferences::preferences() const {
    if (!model)
        throw std::logic_error("Configure or restore the preferences first");
    return *model;
}

bool SemblancePreferences::configure(const Variant &categories, const Variant &retention) {
    return checked(error, "configure", [&] {
        model = std::make_unique<sim::Preferences>(integer(categories, "categories"),
                                                   number(retention, "retention"));
        return true;
    });
}

Dictionary SemblancePreferences::predict() {
    return checked(error, "predict", [&] { return preference(preferences().predict()); });
}

Dictionary SemblancePreferences::observe(const Variant &choice) {
    return checked(error, "observe",
                   [&] { return preference(preferences().observe(integer(choice, "choice"))); });
}

PackedByteArray SemblancePreferences::save() {
    return checked(error, "save", [&] { return bytes(preferences().save()); });
}

bool SemblancePreferences::restore(const Variant &data) {
    return checked(error, "restore", [&] { return restore_state(data, model); });
}

sim::OutcomeLearner &SemblanceOutcomeLearner::learner() const {
    if (owner)
        return *owner->learner();
    if (!model)
        throw std::logic_error("Configure or restore the learner first");
    return *model;
}

bool SemblanceOutcomeLearner::configure(const Variant &names, const Variant &limit,
                                        const Variant &decay) {
    return checked(error, "configure", [&] {
        if (owner)
            throw std::logic_error("Configure the owning agent to replace its learner");
        model = std::make_unique<sim::OutcomeLearner>(
            choices(names), integer(limit, "memory_limit"), flag(decay, "decay"));
        return true;
    });
}

Dictionary SemblanceOutcomeLearner::predict(const Variant &context, const Variant &available) {
    return checked(error, "predict", [&] {
        auto key = text(context, "context", true);
        auto forecast = available.get_type() == Variant::NIL
                            ? learner().predict(key)
                            : learner().predict(key, choices(available));
        Dictionary probabilities, evidence, expected;
        for (const auto &[name, p] : forecast.probabilities) {
            const String choice = string(name);
            probabilities[choice] = p;
            evidence[choice] = forecast.evidence.at(name);
            const auto &estimate = forecast.expected.at(name);
            expected[choice] = estimate ? Variant(*estimate) : Variant();
        }
        return fields(
            {{"probabilities", probabilities},
             {"expected", expected},
             {"evidence", evidence},
             {"observations", forecast.observations},
             {"previous", forecast.previous ? Variant(string(*forecast.previous)) : Variant()},
             {"feedback", forecast.feedback ? Variant(*forecast.feedback) : Variant()},
             {"entropy", forecast.entropy()}});
    });
}

int64_t SemblanceOutcomeLearner::record(const Variant &choice, const Variant &consequence,
                                        const Variant &context) {
    return checked(error, "record", [&] {
        return learner().record(text(choice, "choice", true), optional(consequence, "consequence"),
                                text(context, "context", true));
    });
}

bool SemblanceOutcomeLearner::resolve(const Variant &token, const Variant &consequence) {
    return checked(error, "resolve", [&] {
        learner().resolve(integer(token, "token"), number(consequence, "consequence"));
        return true;
    });
}

bool SemblanceOutcomeLearner::forget(const Variant &context) {
    return checked(error, "forget",
                   [&] { return learner().forget(text(context, "context", true)); });
}

Array SemblanceOutcomeLearner::pending_feedback() {
    return checked(error, "pending_feedback", [&] {
        Array result;
        for (const auto &[token, item] : learner().pending_feedback())
            result.append(fields({{"token", token},
                                  {"context", string(item.first)},
                                  {"choice", string(item.second)}}));
        return result;
    });
}

PackedByteArray SemblanceOutcomeLearner::save() {
    return checked(error, "save", [&] { return bytes(learner().save()); });
}

bool SemblanceOutcomeLearner::restore(const Variant &data) {
    return checked(error, "restore", [&] {
        if (owner)
            throw std::logic_error("Restore the owning agent or use a standalone learner");
        return restore_state(data, model);
    });
}

sim::Agent &SemblanceAgent::agent() const {
    if (!state)
        throw std::logic_error("Configure or restore the agent first");
    return *state;
}

bool SemblanceAgent::configure(const Variant &initial, const Variant &options) {
    return checked(error, "configure", [&] {
        const auto opts = input(options, {"bounds", "learner", "memory_limit"});
        auto values = named_values(initial);
        auto limits = opts.has("bounds") ? bounds(opts["bounds"]) : sim::Agent::Bounds{};
        auto limit = integer(opts.get("memory_limit", 1), "memory_limit");
        std::optional<sim::OutcomeLearner> model;
        if (const auto *source = optional_learner(opts))
            model = *source;
        state = std::make_shared<sim::Agent>(values, std::move(limits), std::move(model), limit);
        attached.unref();
        return true;
    });
}

Ref<SemblanceOutcomeLearner> SemblanceAgent::get_learner() {
    return checked(error, "get_learner", [&] {
        if (agent().learner() && attached.is_null()) {
            attached.instantiate();
            // A retained handle keeps its original SDK state alive across agent replacement
            attached->owner = state;
        }
        return attached;
    });
}

Dictionary SemblanceAgent::evaluate_actions(const Variant &utilities, const Variant &options) {
    String failure;
    auto output = checked(failure, "evaluate_actions", [&] {
        const auto data = dictionary(utilities);
        const auto opts = input(options, {"learner", "context", "influence"});
        sim::Utilities actions;
        actions.reserve(data.size());
        for (const Variant &key : data.keys())
            actions.emplace_back(text(key, "action", true), optional(data[key], "utility"));
        return evaluation(sim::evaluate_actions(actions, optional_learner(opts),
                                                text(opts.get("context", ""), "context", true),
                                                number(opts.get("influence", 0), "influence")));
    });
    return failure.is_empty() ? output : fields({{"error", failure}});
}

Dictionary SemblanceAgent::inspect() {
    return checked(error, "inspect", [&] {
        Dictionary result;
        for (const auto &[key, value] : agent().inspect())
            result[string(key)] = value;
        return result;
    });
}

Variant SemblanceAgent::get_value(const Variant &name) {
    return checked(error, "get_value",
                   [&] { return Variant(agent().get(text(name, "name", true))); });
}

bool SemblanceAgent::set_value(const Variant &name, const Variant &value) {
    return checked(error, "set_value", [&] {
        agent().set(text(name, "name", true), number(value, "value"));
        return true;
    });
}

bool SemblanceAgent::increment(const Variant &name, const Variant &delta) {
    return checked(error, "increment", [&] {
        agent().increment(text(name, "name", true), number(delta, "delta"));
        return true;
    });
}

bool SemblanceAgent::update(const Variant &assignments, const Variant &increments) {
    return checked(error, "update", [&] {
        agent().update(named_values(assignments), named_values(increments));
        return true;
    });
}

bool SemblanceAgent::observe(const Variant &label, const Variant &values, const Variant &position) {
    return checked(error, "observe", [&] {
        agent().observe(
            {text(label, "label", true), named_values(values), optional(position, "position")});
        return true;
    });
}

Dictionary SemblanceAgent::latest() {
    return checked(error, "latest", [&] {
        const auto &event = agent().latest();
        return event ? observation(*event) : Dictionary();
    });
}

Variant SemblanceAgent::get_position() {
    return checked(error, "get_position", [&] {
        const auto position = agent().position();
        return position ? Variant(*position) : Variant();
    });
}

int64_t SemblanceAgent::get_memory_limit() {
    return checked(error, "get_memory_limit", [&] { return agent().memory_limit(); });
}

Array SemblanceAgent::recall(const Variant &label) {
    return checked(error, "recall", [&] {
        std::optional<std::string> key;
        if (label.get_type() != Variant::NIL)
            key = text(label, "label", true);
        Array result;
        for (const auto &event : agent().recall(key))
            result.append(observation(event));
        return result;
    });
}

int64_t SemblanceAgent::forget(const Variant &label) {
    return checked(error, "forget", [&] { return agent().forget(text(label, "label", true)); });
}

PackedByteArray SemblanceAgent::save() {
    return checked(error, "save", [&] { return bytes(agent().save()); });
}

bool SemblanceAgent::restore(const Variant &data) {
    return checked(error, "restore", [&] {
        restore_state(data, state);
        attached.unref();
        return true;
    });
}

sim::Character &SemblanceCharacter::character() const {
    if (!actor)
        throw std::logic_error("Configure or restore the character first");
    return *actor;
}

bool SemblanceCharacter::configure(const Variant &id, const Variant &profile) {
    return checked(error, "configure", [&] {
        auto name = text(id, "character_id");
        actor = profile.get_type() == Variant::NIL ? std::make_unique<sim::Character>(name)
                                                   : object<SemblanceProfile>(profile).create(name);
        return true;
    });
}

Dictionary SemblanceCharacter::respond(const Variant &event, const Variant &recall) {
    return checked(error, "respond", [&] {
        return decision(character().respond(event_data(event), flag(recall, "recall")));
    });
}

Dictionary SemblanceCharacter::observe(const Variant &event) {
    return checked(error, "observe",
                   [&] { return emotion(character().observe(event_data(event))); });
}

bool SemblanceCharacter::advance(const Variant &time, const Variant &options) {
    return checked(error, "advance", [&] {
        const auto d = input(options, {"recovery_rate", "demand", "body_demand", "exertion"});
        character().advance(
            number(time, "time"), number(d.get("recovery_rate", 1), "recovery_rate"),
            number(d.get("demand", 0), "demand"), optional(d.get("body_demand", {}), "body_demand"),
            optional(d.get("exertion", {}), "exertion"));
        return true;
    });
}

Dictionary SemblanceCharacter::inspect() {
    return checked(error, "inspect", [&] { return binding::inspect(character().inspect()); });
}

Array SemblanceCharacter::recent_experiences(const Variant &limit) {
    return checked(error, "recent_experiences", [&] {
        const auto &memory = character().memory();
        auto count = std::min<size_t>(integer(limit, "limit"), memory.size());
        Array result;
        for (auto it = memory.end() - count; it != memory.end(); ++it)
            result.append(experience(*it));
        return result;
    });
}

Dictionary SemblanceCharacter::emotion_at(const Variant &time) {
    return checked(error, "emotion_at",
                   [&] { return emotion(character().emotion_at(number(time, "time"))); });
}

Dictionary SemblanceCharacter::evaluate_actions(const Variant &state, const Variant &actions,
                                                const Variant &options) {
    return checked(error, "evaluate_actions", [&] {
        return evaluation(evaluate(character(), state, candidates(actions), options));
    });
}

Dictionary SemblanceCharacter::evaluate_batch(const Variant &requests, const Variant &best_only) {
    String failure;
    auto output = checked(failure, "evaluate_batch", [&] {
        const bool best = flag(best_only, "best_only");
        Array results;
        Variant previous;
        std::vector<sim::Action> actions;
        const Array items = array(requests, "requests");
        for (const Variant &item : items) {
            const auto request = input(item, {"character", "decision", "actions", "options"});
            auto &owner = object<SemblanceCharacter>(request.get("character", {}));
            auto list = request.get("actions", {});
            // Shared arrays stay alive for this synchronous call only
            if (previous.get_type() == Variant::NIL || !UtilityFunctions::is_same(previous, list)) {
                actions = candidates(list);
                previous = list;
            }
            auto result = evaluate(owner.character(), request.get("decision", {}), actions,
                                   request.get("options", Dictionary()), best);
            if (best)
                results.append(result.best ? Variant(string(*result.best)) : Variant());
            else
                results.append(evaluation(result));
        }
        return fields({{"results", results}});
    });
    return failure.is_empty() ? output : fields({{"error", failure}});
}

bool SemblanceCharacter::set_goal(const Variant &goal) {
    return checked(error, "set_goal", [&] {
        character().set_goal(object<SemblanceGoal>(goal).goal());
        return true;
    });
}

bool SemblanceCharacter::update_goal(const Variant &name, const Variant &changes) {
    return checked(error, "update_goal", [&] {
        const auto d = input(changes, {"priority", "motivation", "progress", "active"});
        sim::GoalUpdate update;
        if (d.has("priority"))
            update.priority = number(d["priority"], "priority");
        if (d.has("motivation"))
            update.motivation = number(d["motivation"], "motivation");
        if (d.has("progress"))
            update.progress = number(d["progress"], "progress");
        if (d.has("active"))
            update.active = flag(d["active"], "active");
        character().update_goal(text(name, "goal name"), update);
        return true;
    });
}

bool SemblanceCharacter::remove_goal(const Variant &name) {
    return checked(error, "remove_goal", [&] {
        character().remove_goal(text(name, "goal name"));
        return true;
    });
}

bool SemblanceCharacter::interact(const Variant &event) {
    return checked(error, "interact", [&] {
        const auto d = input(event, {"time", "event_id", "other_id", "benefit", "reliability",
                                     "harm", "recipient_id", "weight"});
        sim::Interaction interaction{number(d.get("time", {}), "time"),
                                     text(d.get("event_id", {}), "event_id"),
                                     text(d.get("other_id", {}), "other_id"),
                                     optional(d.get("benefit", {}), "benefit"),
                                     optional(d.get("reliability", {}), "reliability"),
                                     optional(d.get("harm", {}), "harm"),
                                     {}};
        if (d.has("recipient_id"))
            interaction.recipient_id = text(d["recipient_id"], "recipient_id");
        interaction.weight = number(d.get("weight", 1), "weight");
        return character().interact(interaction);
    });
}

Dictionary SemblanceCharacter::receive(const Variant &signal, const Variant &recall) {
    return checked(error, "receive", [&] {
        const auto d = input(signal, {"time", "event", "source", "recipient", "expression",
                                      "intensity", "use_trust"});
        auto kind = text(d.get("expression", {}), "expression");
        sim::Expression expression;
        if (kind == "alarm")
            expression = sim::Expression::alarm;
        else if (kind == "reassurance")
            expression = sim::Expression::reassurance;
        else if (kind == "ambiguity")
            expression = sim::Expression::ambiguity;
        else
            throw std::invalid_argument("Expected alarm, reassurance or ambiguity");
        auto response = character().receive(
            {number(d.get("time", {}), "time"), text(d.get("event", {}), "event"),
             text(d.get("source", {}), "source"), text(d.get("recipient", {}), "recipient"),
             expression, number(d.get("intensity", {}), "intensity"),
             flag(d.get("use_trust", false), "use_trust")},
            flag(recall, "recall"));
        return response ? decision(*response) : Dictionary();
    });
}

Dictionary SemblanceCharacter::relationship(const Variant &id) {
    return checked(error, "relationship", [&] {
        return binding::relationship(character().relationship(text(id, "other_id")));
    });
}

bool SemblanceCharacter::forget_relationship(const Variant &id) {
    return checked(error, "forget_relationship", [&] {
        character().forget_relationship(text(id, "other_id"));
        return true;
    });
}

Dictionary SemblanceCharacter::expectation(const Variant &label, const Variant &witnessed) {
    return checked(error, "expectation", [&] {
        return binding::expectation(
            character().expectation(text(label, "label"), flag(witnessed, "witnessed")));
    });
}

Dictionary SemblanceCharacter::learn(const Variant &label, const Variant &adverse,
                                     const Variant &options) {
    return checked(error, "learn", [&] {
        const auto d = input(options, {"witnessed", "retention", "weight"});
        return binding::expectation(character().learn(
            text(label, "label"), flag(adverse, "adverse"),
            flag(d.get("witnessed", false), "witnessed"),
            number(d.get("retention", 1), "retention"), number(d.get("weight", 1), "weight")));
    });
}

bool SemblanceCharacter::set_adaptation(const Variant &enabled) {
    return checked(error, "set_adaptation", [&] {
        character().set_adaptation(flag(enabled, "enabled"));
        return true;
    });
}

Dictionary SemblanceCharacter::adaptation_at(const Variant &label, const Variant &time,
                                             const Variant &danger) {
    return checked(error, "adaptation_at", [&] {
        return adaptation(character().adaptation_at(text(label, "label"), number(time, "time"),
                                                    number(danger, "danger")));
    });
}

bool SemblanceCharacter::resolve_adaptation(const Variant &id, const Variant &time,
                                            const Variant &adverse) {
    return checked(error, "resolve_adaptation", [&] {
        character().resolve_adaptation(integer(id, "event_id"), number(time, "time"),
                                       flag(adverse, "adverse"));
        return true;
    });
}

bool SemblanceCharacter::reset_adaptation(const Variant &label) {
    return checked(error, "reset_adaptation", [&] {
        if (label.get_type() == Variant::NIL)
            character().reset_adaptation();
        else
            character().reset_adaptation(text(label, "label"));
        return true;
    });
}

PackedByteArray SemblanceCharacter::save() {
    return checked(error, "save", [&] { return bytes(character().save()); });
}

bool SemblanceCharacter::restore(const Variant &data) {
    return checked(error, "restore", [&] { return restore_state(data, actor); });
}
} // namespace godot
