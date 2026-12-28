#include <semblance/semblance.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace semblance {
namespace {
bool valid(double x) {
    return x >= 0 && x <= 1;
}
double unit(double x) {
    return std::clamp(x, 0., 1.);
}
double decay(double dt, double half) {
    return std::pow(.5, dt / half);
}
void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("Invalid Semblance observation or parameter");
}
double adjusted(double danger, double tendency) {
    return danger + .5 * (1 - danger) * tendency * (tendency < 0 ? danger : 1.);
}
bool social_weights(const Action &a) {
    return a.trust || a.affinity || a.familiarity || a.threat;
}
} // namespace

bool Character::identifier(std::string_view name) {
    return name.size() <= 64 && name.find_first_not_of(' ') != name.npos &&
           std::ranges::all_of(name, [](unsigned char c) { return c >= 32 && c <= 126; });
}

double Relationship::familiarity() const {
    const double mass = direct.exposure + witnessed.exposure;
    return mass / (2 + mass);
}

double Relationship::trust() const {
    const double mass = direct.reliability_weight + witnessed.reliability_weight;
    return (2 * (direct.reliability + witnessed.reliability) - mass) / (2 + mass);
}

double Relationship::affinity() const {
    return (direct.benefit + witnessed.benefit) /
           (2 + (direct.benefit_weight + witnessed.benefit_weight));
}

double Relationship::threat() const {
    const double mass = direct.harm_weight + witnessed.harm_weight;
    return (2 * (direct.harm + witnessed.harm) - mass) / (2 + mass);
}

const Relationship *Character::find_person(std::string_view key) const {
    auto it = std::ranges::find(people, key, &Relationship::other_id);
    return it == people.end() ? nullptr : &*it;
}

Relationship Character::relationship(std::string_view key) const {
    require(identifier(key) && key != identity);
    if (auto r = find_person(key))
        return *r;
    Relationship unknown;
    unknown.other_id = key;
    return unknown;
}

void Character::forget_relationship(std::string_view key) {
    auto it = std::ranges::find(people, key, &Relationship::other_id);
    require(it != people.end());
    people.erase(it);
}

bool Character::interact(const Interaction &e) {
    require(identifier(identity) && identifier(e.event_id) && identifier(e.other_id) &&
            e.other_id != identity &&
            (!e.recipient_id || (identifier(*e.recipient_id) && *e.recipient_id != e.other_id &&
                                 *e.recipient_id != identity)) &&
            std::isfinite(e.time) && e.time >= 0 && valid(e.weight) && e.weight > 0 &&
            std::abs(e.benefit.value_or(0)) <= 1 && valid(e.reliability.value_or(0)) &&
            valid(e.harm.value_or(0)));
    if (std::ranges::find(interactions, e.event_id) != interactions.end())
        return false;
    require(!last_interaction || e.time >= *last_interaction);
    auto it = std::ranges::find(people, e.other_id, &Relationship::other_id);
    if (it == people.end()) {
        if (people.size() == capacity)
            people.erase(people.begin());
        people.emplace_back().other_id = e.other_id;
    } else {
        require(it->direct.count + it->witnessed.count < (1ULL << 53) - 1);
        std::rotate(it, it + 1, people.end());
    }
    auto &r = people.back();
    r.last_time = last_interaction = e.time;
    if (e.recipient_id)
        r.last_witnessed_recipient = e.recipient_id;
    auto &channel = e.recipient_id ? r.witnessed : r.direct;
    ++channel.count;
    channel.exposure += e.weight;
    auto add = [&](std::optional<double> value, double &sum, double &weight) {
        if (value) {
            sum += e.weight * *value;
            weight += e.weight;
        }
    };
    add(e.reliability, channel.reliability, channel.reliability_weight);
    add(e.benefit, channel.benefit, channel.benefit_weight);
    add(e.harm, channel.harm, channel.harm_weight);
    if (interactions.size() == social_limit)
        interactions.erase(interactions.begin());
    interactions.push_back(e.event_id);
    return true;
}

void Character::validate(const Experience &e) {
    require(!e.label.empty() && std::isfinite(e.valence) && std::isfinite(e.arousal) &&
            valid(e.control) && valid(e.uncertainty) && valid(e.danger) && e.weight > 0 &&
            e.weight <= 1 && std::abs(e.stimulus.value_or(0)) <= 1 &&
            std::abs(e.consequence.value_or(0)) <= 1 && !(e.outcome && e.consequence));
}

void Character::set_goal(Goal goal) {
    require(objectives.size() < goal_limit && identifier(goal.name) && valid(goal.priority) &&
            valid(goal.motivation) && valid(goal.progress) && goal.progress < 1);
    auto it = std::ranges::lower_bound(objectives, goal.name, {}, &Goal::name);
    require(it == objectives.end() || it->name != goal.name);
    objectives.insert(it, std::move(goal));
}

std::vector<Goal>::iterator Character::find_goal(std::string_view name) {
    auto it = std::ranges::lower_bound(objectives, name, {}, &Goal::name);
    require(it != objectives.end() && it->name == name);
    return it;
}

void Character::update_goal(std::string_view name, GoalUpdate change) {
    auto it = find_goal(name);
    require(change.priority || change.motivation || change.progress || change.active);
    const double priority = change.priority.value_or(it->priority);
    const double motivation = change.motivation.value_or(it->motivation);
    const double progress = change.progress.value_or(it->progress);
    require(valid(priority) && valid(motivation) && valid(progress));
    if (progress == 1) {
        objectives.erase(it);
        return;
    }
    it->priority = priority;
    it->motivation = motivation;
    it->progress = progress;
    it->active = change.active.value_or(it->active);
}

void Character::remove_goal(std::string_view name) {
    objectives.erase(find_goal(name));
}

void Character::score_goals(const Action &action, ActionScore *score, bool explain) const {
    require(action.goals.size() <= goal_limit);
    std::array<const std::pair<std::string, double> *, goal_limit> links;
    auto end = links.begin();
    bool ordered = true;
    for (const auto &link : action.goals) {
        require(identifier(link.first) && std::abs(link.second) <= 1);
        if (end != links.begin() && end[-1]->first > link.first)
            ordered = false;
        *end++ = &link;
    }
    if (!ordered)
        std::sort(links.begin(), end, [](auto a, auto b) { return a->first < b->first; });
    std::string_view previous;
    double total = 0;
    for (auto it = links.begin(); it != end; ++it) {
        const auto &[name, alignment] = **it;
        require(name != previous);
        previous = name;
        if (!score || !alignment)
            continue;
        auto goal = std::ranges::lower_bound(objectives, name, {}, &Goal::name);
        if (goal == objectives.end() || goal->name != name)
            continue;
        const double priority = goal->effective_priority();
        if (priority) {
            const double value = priority * alignment;
            total += value;
            if (explain)
                score->goals.push_back({name, priority, alignment, value});
        }
    }
    if (score)
        score->goal_utility = std::clamp(total, -1., 1.);
}

std::vector<ActionScore> ActionEvaluation::ranked() const {
    auto ordered = scores;
    std::ranges::stable_sort(ordered, std::greater{}, &ActionScore::score);
    return ordered;
}

ActionEvaluation Character::evaluate_actions(const Decision &d, const std::vector<Action> &actions,
                                             const OutcomeLearner *learner,
                                             const std::string &context, double influence,
                                             bool explain,
                                             std::optional<std::string_view> other_id) const {
    require(!other_id || (identifier(*other_id) && *other_id != identity));
    require(valid(influence) && (!influence || (learning && learner)));
    for (double x : {d.self_preservation, d.cooperation, d.hesitation, d.avoidance, d.withdrawal,
                     d.initiative})
        require(valid(x));

    ActionEvaluation result;
    std::unordered_set<std::string_view> seen;
    std::vector<std::string> available;
    const bool small = actions.size() <= 16;
    if (!small)
        seen.reserve(actions.size());
    if (learner)
        available.reserve(actions.size());
    for (auto it = actions.begin(); it != actions.end(); ++it) {
        const auto &a = *it;
        const bool unique =
            small ? std::ranges::find(actions.begin(), it, a.name, &Action::name) == it
                  : seen.insert(a.name).second;
        bool named = false;
        for (unsigned char c : a.name) {
            require(c != 0);
            named |= c != ' ' && (c < '\t' || c > '\r');
        }
        require(named && unique);
        for (double weight :
             {a.bias, a.self_preservation, a.cooperation, a.hesitation, a.avoidance, a.withdrawal,
              a.initiative, a.trust, a.affinity, a.familiarity, a.threat})
            require(std::abs(weight) <= 1);
        if (a.other_id)
            require(identifier(*a.other_id) && *a.other_id != identity);
        else
            require(other_id || !social_weights(a));
        if (!a.available) {
            if (!a.goals.empty())
                score_goals(a, nullptr, false);
            result.excluded.push_back(a.name);
        } else if (learner)
            available.push_back(a.name);
    }
    std::optional<Forecast> forecast;
    if (!available.empty())
        forecast = learner->forecast(context, available, false);
    result.scores.reserve(actions.size() - result.excluded.size());
    for (const auto &a : actions) {
        if (!a.available)
            continue;
        auto &s = result.scores.emplace_back();
        s.name = a.name;
        s.bias = a.bias;
        s.self_preservation = a.self_preservation * d.self_preservation;
        s.cooperation = a.cooperation * d.cooperation;
        s.hesitation = a.hesitation * d.hesitation;
        s.avoidance = a.avoidance * d.avoidance;
        s.withdrawal = a.withdrawal * d.withdrawal;
        s.initiative = a.initiative * d.initiative;
        if (forecast)
            s.probability = forecast->probabilities.at(a.name);
        s.learned = influence * s.probability.value_or(0);
        s.score = s.behavioral() + s.learned;
        if (!a.goals.empty()) {
            score_goals(a, &s, explain);
            s.score += s.goal_utility;
        }
        if ((a.other_id || other_id) && (explain || social_weights(a))) {
            const std::string_view key = a.other_id ? std::string_view(*a.other_id) : *other_id;
            const auto *r = find_person(key);
            if (!r && !explain)
                continue;
            const double trust = r ? a.trust * r->trust() : 0;
            const double affinity = r ? a.affinity * r->affinity() : 0;
            const double familiarity = r ? a.familiarity * r->familiarity() : 0;
            const double threat = r ? a.threat * r->threat() : 0;
            s.social_utility = std::clamp(trust + affinity + familiarity + threat, -1., 1.);
            s.score += s.social_utility;
            if (explain)
                s.social = std::make_shared<SocialContribution>(r ? *r : relationship(key), trust,
                                                                affinity, familiarity, threat);
        }
    }
    if (!result.scores.empty())
        result.best = std::ranges::max_element(result.scores, {}, &ActionScore::score)->name;
    return result;
}

Performance performance(const Personality &traits, const Appraisal &a, const Emotion &e,
                        double proficiency, double resilience, double pressure, double expectation,
                        const std::optional<Physiology> &body) {
    double strain = body ? body->strain : 0, exertion = body ? body->exertion.value_or(0) : 0;
    for (double v : {proficiency, resilience, pressure, strain, exertion, a.control, a.uncertainty,
                     a.familiarity, a.danger, e.fear, e.distress, e.anger, e.arousal, traits.agency,
                     traits.caution})
        require(valid(v));
    require(std::abs(expectation) <= 1 && std::isfinite(a.remembered_adversity));
    double control = .7 * a.control + .3 * traits.agency;
    double threat = unit(a.danger + .15 * expectation);
    double demand = .32 * pressure + .28 * e.distress + .20 * e.fear + .20 * threat;
    double load = unit(demand * (1 + .25 * e.arousal * (1 - control)) + .18 * strain);
    double cost =
        load * (1 - .35 * resilience) * (1 - .30 * proficiency) * (1 - .18 * a.familiarity);
    double motor = cost * (.55 + .25 * (1 - e.composure()) + .20 * (1 - control)) + .2 * exertion;
    double attention = cost * (.45 + .35 * a.uncertainty + .20 * (1 - control));
    return {load, 1 - unit(motor), 1 - attention,
            attention * (.45 + .35 * traits.caution + .20 * a.uncertainty)};
}

double Expectation::uncertainty() const {
    double p = probability();
    return std::sqrt(p * (1 - p) / (support + 3));
}

Expectation Expectation::updated(bool outcome, double retention, double weight) const {
    require(consistent() && observations + 1 < (1ULL << 53) && valid(retention) && valid(weight) &&
            weight > 0);
    return {adverse * retention + weight * outcome, support * retention + weight, observations + 1};
}

Preferences::Preferences(size_t categories, double r) : weights(categories), retention(r) {
    require(categories >= 2 && valid(r));
}

Preference Preferences::predict() const {
    double mass = std::accumulate(weights.begin(), weights.end(), 0.);
    Preference p{weights, observations, mass};
    const double total = mass + weights.size();
    for (double &x : p.probabilities) {
        x = (x + 1) / total;
        if (x == 1)
            x = 1 - 1 / total;
    }
    return p;
}

double Preference::uncertainty(size_t choice) const {
    double p = probabilities.at(choice);
    return std::sqrt(p * (1 - p) / (evidence + (probabilities.size() + 1)));
}

double Preference::majority_lower_bound(size_t choice) const {
    const double margin = std::max(0., probabilities.at(choice) - .5);
    const double deviation = uncertainty(choice);
    return margin ? margin * margin / (margin * margin + deviation * deviation) : 0;
}

Preference Preferences::observe(size_t choice) {
    require(choice < weights.size() && observations < (1ULL << 53) - 1);
    auto prior = predict();
    if (retention != 1)
        for (auto &x : weights)
            x *= retention;
    weights[choice] += 1;
    ++observations;
    return prior;
}

Character::Character(std::string id, Personality p, bool learn, size_t n,
                     std::optional<Profile> body, bool outcomes, size_t relationship_limit,
                     bool adaptation)
    : identity(std::move(id)), personality(p), learning(learn), recall_outcomes(outcomes),
      adapting(adaptation), limit(n), capacity(relationship_limit) {
    require(capacity && capacity <= social_limit);
    require(std::isfinite(p.valence_sensitivity) && p.valence_sensitivity >= 0 &&
            std::isfinite(p.arousal_sensitivity) && p.arousal_sensitivity >= 0 &&
            std::isfinite(p.half_life) && p.half_life > 0 && valid(p.agency) &&
            valid(p.affiliation) && valid(p.caution) && valid(p.social_susceptibility));
    if (body) {
        validate(*body);
        physiology.emplace().profile = *body;
    }
}

double Character::ResponseTrace::retention(double now) const {
    return observations ? decay(now - learned_at, 3600) : 1.;
}

const Character::ResponseTrace *Character::response(std::string_view label) const {
    auto it = std::ranges::find(responses, label, &ResponseTrace::label);
    return it == responses.end() ? nullptr : &*it;
}

Adaptation Character::adaptation_at(std::string_view label, double now, double danger) const {
    require(identifier(label) && valid(danger) && std::isfinite(now) && now >= adaptation_time &&
            (!time || now >= *time));
    Adaptation a;
    a.label = label;
    a.baseline = danger;
    a.enabled = adapting;
    if (auto t = response(label)) {
        a.observations = t->observations;
        if (t->pending)
            a.pending_id = t->event_id;
        a.retention = t->retention(now);
        a.tendency = t->tendency * a.retention;
    }
    a.effective = adapting ? adjusted(danger, a.tendency) : danger;
    return a;
}

void Character::adapt(std::string label, uint64_t id, double now, double weight,
                      std::optional<bool> adverse) {
    auto it = std::ranges::find(responses, label, &ResponseTrace::label);
    ResponseTrace next{std::move(label), id};
    next.time = next.learned_at = now;
    if (it != responses.end()) {
        next.observations = it->observations;
        next.tendency = it->tendency;
        if (adverse)
            next.tendency *= it->retention(now);
        else if (it->observations)
            next.learned_at = it->learned_at;
        responses.erase(it);
    } else if (responses.size() == adaptation_limit)
        responses.erase(responses.begin());
    if (adverse) {
        next.tendency += (.25 * weight) * ((*adverse ? 1. : -1.) - next.tendency);
        ++next.observations;
    } else
        next.pending = weight;
    responses.push_back(std::move(next));
    last_id = std::max(last_id, id);
    adaptation_time = now;
}

void Character::resolve_adaptation(uint64_t id, double now, bool adverse) {
    auto it = std::ranges::find(responses, id, &ResponseTrace::event_id);
    require(adapting && it != responses.end() && it->pending && std::isfinite(now) &&
            now >= adaptation_time && (!time || now >= *time));
    adapt(it->label, id, now, it->pending, adverse);
}

void Character::reset_adaptation(std::optional<std::string_view> label) {
    if (!label) {
        responses.clear();
        return;
    }
    require(identifier(*label));
    auto it = std::ranges::find(responses, *label, &ResponseTrace::label);
    if (it != responses.end())
        responses.erase(it);
}

void Character::validate(const Profile &p) {
    require(p.resting >= 0 && p.resting <= .5 && p.sensitivity >= .25 && p.sensitivity <= 2 &&
            p.coupling >= 0 && p.coupling <= .2);
    for (double half : {p.onset, p.recovery, p.strain, p.physical})
        require(half >= 1 && half <= 600);
}

Expectation Character::expectation(const std::string &key, bool witnessed) const {
    const auto &channel = beliefs[witnessed];
    auto it = channel.find(key);
    return it == channel.end() ? Expectation{} : it->second;
}

Expectation Character::learn(const std::string &key, bool adverse, bool witnessed, double retention,
                             double weight) {
    require(!key.empty());
    auto &channel = beliefs[witnessed];
    const auto it = channel.lower_bound(key);
    const auto prior = it != channel.end() && it->first == key ? it->second : Expectation{};
    const auto posterior = prior.updated(adverse, retention, weight);
    if (!learning)
        return prior;
    return channel.insert_or_assign(it, key, posterior)->second;
}

Emotion Character::emotion_at(double now, double rate) const {
    require(std::isfinite(now) && valid(rate) && (!time || now >= *time) &&
            ((!adapting && !last_id) || now >= adaptation_time));
    if (!time || now == *time || rate == 0)
        return emotion;
    double r = decay((now - *time) * rate, personality.half_life);
    return {emotion.valence * r, emotion.arousal * r, emotion.fear * r, emotion.anger * r,
            emotion.distress * r};
}

void Character::advance(double now, double rate, double demand, std::optional<double> body_demand,
                        std::optional<double> exertion) {
    require(valid(demand));
    auto next = emotion_at(now, rate);
    advance_body(now, body_demand.value_or(demand), exertion);
    const auto &p = personality;
    double drive = demand * p.arousal_sensitivity / 12;
    if (drive && time && now > *time) {
        double total = rate / p.half_life + drive;
        double keep = std::pow(.5, (now - *time) * total);
        double load = (1 - keep) * drive / total;
        double vulnerability = (1 + p.caution - p.agency) / 2;
        next.valence = emotion.valence * keep - load * std::min(.8, .45 * p.valence_sensitivity);
        next.arousal = emotion.arousal * keep + load * .85;
        next.fear = emotion.fear * keep + load * (.22 + .55 * vulnerability);
        next.distress = emotion.distress * keep + load * (.18 + .52 * vulnerability);
    }
    emotion = next;
    time = now;
}

void Character::reset_body(double now) {
    require(std::isfinite(now));
    if (!physiology)
        return;
    *physiology = Physiology{.profile = physiology->profile, .time = now, .exertion = {}};
    samples.clear();
    pending.reset();
    last_sample.reset();
    body_context.clear();
}

void Character::advance_body(double now, double demand, std::optional<double> exertion) {
    if (!physiology)
        return;
    require(std::isfinite(now) && valid(demand) && valid(exertion.value_or(0)));
    if (!physiology->time || now < *physiology->time)
        return reset_body(now);
    auto &b = *physiology;
    double dt = now - *b.time;
    b.time = now;
    if (demand || exertion.value_or(0))
        pending.reset();
    if (!dt)
        return;
    if (!std::isfinite(dt))
        return reset_body(now);
    const auto &p = b.profile;
    b.demand = demand;
    double target = unit(demand * p.sensitivity);
    double adjustment =
        body_context.empty() ? 0 : expectation("physiology/recovery/" + body_context).influence();
    bool rising = target > b.acute;
    double half = rising ? p.onset : p.recovery * (1 + .2 * adjustment);
    double k = std::log(2.) / half, j = std::log(2.) / p.strain;
    double a = std::exp(-k * dt), s = std::exp(-j * dt);
    double cross = std::abs(k - j) < 1e-10 ? j * dt * s : j * (a - s) / (j - k);
    b.strain = unit(target + (b.strain - target) * s + (b.acute - target) * cross);
    b.acute = unit(target + (b.acute - target) * a);
    if (rising)
        b.peak = b.acute;
    if (exertion)
        b.exertion = unit(*exertion + (b.exertion.value_or(0) - *exertion) *
                                          std::exp(-std::log(2.) * dt / p.physical));
    else
        b.exertion.reset();
}

void Character::cue(double intensity, double familiarity, double influence) {
    auto &b = *physiology;
    if (!intensity)
        return;
    pending.reset();
    if (intensity < 0)
        b.acute *= 1 + intensity;
    else {
        double pulse = intensity * b.profile.sensitivity * (1 + .2 * familiarity * influence);
        if (pulse > b.acute)
            b.acute = b.peak = unit(pulse);
    }
}

bool Character::valid_context(std::string_view key) {
    if (key.size() <= 64)
        return !key.empty();
    // Python limits keys to 64 Unicode code points
    unsigned remaining = 0, count = 0;
    for (unsigned char byte : key) {
        if (remaining) {
            if ((byte & 0xc0) != 0x80)
                return false;
            --remaining;
        } else {
            if (++count > 64 || (byte >= 0x80 && byte < 0xc2) || byte > 0xf4)
                return false;
            remaining = (byte >= 0xc2) + (byte >= 0xe0) + (byte >= 0xf0);
        }
    }
    return remaining == 0;
}

std::optional<Expectation> Character::measure(const Measurement &s) {
    require(std::isfinite(s.time) && valid(s.excess) && valid_context(s.context));
    if (!physiology || (last_sample && s.time <= *last_sample) ||
        (physiology->time && s.time < *physiology->time))
        return {};
    const auto previous = pending;
    const bool independent = s.independent && !s.contaminated;
    if (independent)
        advance(s.time);
    pending.reset();
    last_sample = s.time;
    if (!independent)
        return {};
    if (s.followup) {
        if (!previous || previous->context != s.context || s.time - previous->time < 59 ||
            s.time - previous->time > 61)
            return {};
        return learn("physiology/recovery/" + s.context, s.excess > previous->excess / 2, false,
                     .95);
    }
    if (s.excess < .05)
        return {};
    pending = s;
    auto it = std::ranges::find(samples, s.context, &Measurement::context);
    if (it == samples.end()) {
        if (samples.size() == 64)
            samples.pop_front();
        samples.push_back(s);
        return {};
    }
    const double elapsed = s.time - it->time, change = s.excess - it->excess;
    *it = s;
    if (elapsed <= 61 || std::abs(change) < .05)
        return {};
    return learn("physiology/response/" + s.context, change > 0, false, .95);
}

std::pair<double, double> Character::context(const std::string &key, double now, double demand) {
    require(valid_context(key) && std::isfinite(now) && valid(demand));
    require(places.empty() || now >= places.back().time);
    auto it = std::ranges::find(places, key, &Trace::key);
    double residual = 0, exposure = 0;
    if (it != places.end()) {
        const double dt = now - it->time;
        const double gain = dt <= 3 && it + 1 == places.end() ? 1. / 25 : 0;
        const double rate = gain + 1. / 480, equilibrium = gain / rate;
        residual = it->impact * decay(dt, 80);
        exposure = equilibrium + (it->amount - equilibrium) * std::pow(.5, dt * rate);
        places.erase(it);
    }
    if (places.size() == std::min<size_t>(32, limit ? limit : 32))
        places.pop_front();
    places.push_back({key, now, exposure, std::max(residual, demand)});
    return {exposure, residual};
}

Decision Character::tendencies(const Appraisal &a, const Emotion &e) const {
    const auto &p = personality;
    const double composure = e.composure();
    const double preserve = unit(.5 * a.danger + .3 * e.fear + .2 * p.caution);
    return {
        a,
        e,
        preserve,
        unit(.55 * p.affiliation + .3 * composure + .15 * std::max(e.valence, 0.) - .3 * e.anger),
        unit(.4 * a.uncertainty + .3 * e.fear + .3 * (1 - a.control)),
        unit(.6 * preserve + .25 * e.fear + .15 * a.uncertainty),
        unit(.4 * preserve + .4 * e.distress + .2 * (1 - a.control)),
        unit(.4 * p.agency + .3 * a.control + .3 * composure - .3 * preserve - .2 * a.uncertainty)};
}

Appraisal Character::appraise(const Experience &e, const Expectation &prior, double mass,
                              double impact, double evidence, double feeling) {
    double familiarity = mass / (1 + mass);
    double remembered = (impact + feeling / (1 + mass)) / (1 + evidence);
    double control =
        unit(.65 * e.control + .35 * personality.agency - .2 * (impact / (1 + evidence)));
    double uncertainty = unit(.5 * e.uncertainty + .3 * prior.uncertainty() * std::sqrt(12.) +
                              .2 * (1 - familiarity));
    if (physiology) {
        double stimulus = e.stimulus.value_or(e.danger);
        double load = .5 * (physiology->acute + physiology->strain);
        double shift = physiology->profile.coupling * stimulus * load * (1 - control);
        control = unit(control - shift);
        uncertainty = unit(uncertainty + shift);
        if (stimulus) {
            body_context = e.label;
            cue(stimulus, familiarity, expectation("physiology/response/" + e.label).influence());
        }
    }
    double cue_danger = e.danger;
    if (adapting)
        if (auto t = response(e.label))
            cue_danger = adjusted(cue_danger, t->tendency * t->retention(e.time));
    double danger = unit(
        cue_danger * (1 + .4 * (personality.caution - control) + .5 * (prior.probability() - .5)) +
        .35 * remembered);
    return {control,
            uncertainty,
            familiarity,
            remembered,
            danger,
            evidence / (1 + evidence),
            -impact / (1 + evidence)};
}

Emotion Character::record(const Experience &e, const Expectation &prior, Appraisal *a,
                          bool use_memory) {
    validate(e);
    auto state = emotion_at(e.time);
    if (e.adaptation_id)
        require(adapting && identifier(e.label) && e.adaptation_id > last_id &&
                e.adaptation_id <= max_id && !e.consequence);
    else if (learning && e.outcome)
        require(expectation(e.label).observations < (1ULL << 53) - 1);
    auto trace = std::ranges::find_if(trace_order, [&](size_t slot) {
        const auto &t = traces[slot];
        return t.key == e.label && t.location == e.location && t.other_id == e.other_id;
    });
    double mass = 0, impact = 0, evidence = 0, feeling = 0;
    if (trace != trace_order.end()) {
        const auto &t = traces[*trace];
        const double retained = decay(e.time - t.time, 120);
        mass = t.amount * retained;
        impact = t.impact * retained;
        evidence = t.evidence * retained;
        feeling = t.feeling * retained;
    }
    advance_body(e.time);
    if (a) {
        bool outcomes = use_memory && recall_outcomes;
        *a = appraise(e, prior, use_memory ? mass : 0, outcomes ? impact : 0,
                      outcomes ? evidence : 0, outcomes ? feeling : 0);
    } else if (physiology)
        cue(e.stimulus.value_or(e.danger), 0, 0);

    double scale = learning ? 1 + .4 * (prior.probability() - .5) : 1;
    scale *= e.weight;
    double gain = a ? a->gain() : 1;
    state.valence = std::clamp(
        state.valence + e.valence * personality.valence_sensitivity * (scale * gain), -1., 1.);
    if (a && e.arousal > 0)
        gain = a->gain(true);
    double impulse = e.arousal * personality.arousal_sensitivity * (scale * gain);
    if (impulse > 0)
        impulse = std::min(1., impulse) * (1 - state.arousal);
    state.arousal = unit(state.arousal + impulse);
    if (a) {
        double negative = std::max(0., -state.valence), blend = .4 * e.weight;
        state.fear = (1 - blend) * state.fear +
                     blend * a->danger * (1 - a->control + state.arousal + a->uncertainty) / 3;
        state.anger = (1 - blend) * state.anger + blend * negative * a->control * state.arousal;
        state.distress = (1 - blend) * state.distress + blend * negative * (1 - a->control);
    }
    auto value = e.consequence;
    if (e.adaptation_id)
        adapt(e.label, e.adaptation_id, e.time, e.weight, e.outcome);
    if (e.outcome && !e.adaptation_id) {
        if (learning)
            learn(e.label, *e.outcome);
        else
            value = *e.outcome ? -1. : 0.;
    } else if (!value && e.valence)
        feeling -= e.weight * std::clamp(e.valence, -1., 1.);
    if (value) {
        impact -= e.weight * *value;
        evidence += e.weight;
    }
    // Refresh eviction order without copying the context strings on every visit
    if (trace == trace_order.end()) {
        if (limit && traces.size() == limit)
            trace = trace_order.begin();
        else {
            trace = trace_order.insert(trace_order.end(), traces.size());
            traces.emplace_back();
        }
        auto &entry = traces[*trace];
        entry.key = e.label;
        entry.location = e.location;
        entry.other_id = e.other_id;
    }
    auto &next = traces[*trace];
    next.time = e.time;
    next.amount = mass + e.weight;
    next.impact = impact;
    next.evidence = evidence;
    next.feeling = feeling;
    std::rotate(trace, trace + 1, trace_order.end());
    history.push_back(e); // The input may reference the oldest event
    if (limit && history.size() > limit)
        history.pop_front();
    ++count;
    time = history.back().time;
    return emotion = state;
}

Emotion Character::observe(const Experience &e) {
    return record(e, expectation(e.label), nullptr, false);
}

Decision Character::respond(const Experience &e, bool use_memory,
                            std::optional<Expectation> external) {
    require(!external || external->consistent());
    const auto prior = learning && external ? *external : expectation(e.label);
    Appraisal appraisal;
    const auto state = record(e, prior, &appraisal, use_memory);
    return tendencies(appraisal, state);
}

std::optional<Decision> Character::receive(const SocialSignal &s, bool use_memory,
                                           std::optional<Expectation> external) {
    require(!s.event.empty() && !s.source.empty() && !s.recipient.empty() && valid(s.intensity) &&
            std::isfinite(s.time) && (!external || external->consistent()));
    if (s.recipient != identity || s.source == identity ||
        std::ranges::find(received, s.event) != received.end())
        return {};
    auto before = emotion_at(s.time);
    if (s.use_trust)
        require(identifier(s.source) && s.time >= last_interaction.value_or(0));
    struct Cue {
        const char *name;
        double direction, valence, arousal, danger, uncertainty, stimulus;
    };
    static constexpr std::array<Cue, 3> cues{{{"social alarm", -1, -.16, .20, .55, .7, .55},
                                              {"social reassurance", 1, .12, -.16, 0, .1, -.25},
                                              {"social ambiguity", 0, -.04, .06, .1, 1, .1}}};
    const auto index = static_cast<size_t>(s.expression);
    require(index < cues.size());
    const auto &c = cues[index];
    if (limit && received.size() == limit)
        received.pop_front();
    received.push_back(s.event);
    double load = social_load * decay(s.time - social_time.value_or(s.time), 20);
    double susceptibility = personality.social_susceptibility;
    double trust = 0, conflict = 0, strength = 0, balance = 0;
    auto it = use_memory ? std::ranges::find(signals, s.source, &Trace::key) : signals.end();
    if (it != signals.end()) {
        const double retained = decay(s.time - it->time, 120);
        strength = it->amount * retained;
        balance = it->impact * retained;
        double familiar = strength / (2 + strength),
               agreement = c.direction * balance / (1 + strength);
        conflict = std::max(0., -agreement);
        if (c.direction > 0)
            trust = std::max(0., agreement) * familiar * personality.affiliation;
        susceptibility = unit(susceptibility * (1 + .3 * agreement - .12 * familiar + .22 * trust));
    }
    if (learning && external && c.direction)
        susceptibility = unit(susceptibility * (1 - .25 * c.direction * external->influence()));
    if (s.use_trust)
        if (auto r = find_person(s.source))
            susceptibility = unit(susceptibility * (1 + r->trust()));
    double weight = s.intensity * susceptibility * (1 - load);
    if (weight < .01)
        return {};
    if (use_memory) {
        if (it != signals.end())
            signals.erase(it);
        if (signals.size() == std::min<size_t>(64, limit ? limit : 64))
            signals.pop_front();
        signals.push_back(
            {s.source, s.time, strength + s.intensity, balance + c.direction * s.intensity});
    }
    social_load = load + weight;
    social_time = s.time;
    const double valence =
        c.valence * (1 - std::max(0., c.valence > 0 ? before.valence : -before.valence));
    const double arousal = c.arousal > 0 ? c.arousal : c.arousal * before.arousal;
    const double control = .5 + .12 * trust * weight;
    const double uncertainty =
        unit(.5 + weight * (c.uncertainty - .5 + .22 * conflict - .14 * trust));
    return respond({s.time,
                    c.name,
                    valence,
                    arousal,
                    {},
                    control,
                    uncertainty,
                    c.danger * weight,
                    weight,
                    c.stimulus * weight,
                    {},
                    {},
                    s.source},
                   use_memory);
}
} // namespace semblance
