#include "internal.hpp"
#include "serialization.hpp"
#include <functional>
#include <unordered_set>
namespace semblance {
using namespace detail;

namespace {
void check_name(std::string_view name, bool unique) {
    require(serialization::valid_name(name), "Expected a nonblank UTF-8 action name without nulls");
    require(unique, "Duplicate action name");
}

template <class Score>
void apply_prediction(Score &row, const std::optional<Forecast> &forecast, double influence) {
    if (forecast)
        row.probability = forecast->probabilities.at(row.name);
    row.learned = influence * row.probability.value_or(0);
}

template <class Score> std::vector<Score> ranked_scores(std::vector<Score> scores) {
    std::ranges::stable_sort(scores, std::greater{}, &Score::score);
    return scores;
}

template <class Score> std::optional<std::string> winner(const std::vector<Score> &scores) {
    if (scores.empty())
        return {};
    return std::ranges::max_element(scores, {}, &Score::score)->name;
}

bool social_weights(const Action &a) {
    return a.trust || a.affinity || a.familiarity || a.threat;
}
} // namespace

std::vector<UtilityScore> Ranking::ranked() const {
    return ranked_scores(scores);
}

Ranking evaluate_actions(const Utilities &utilities, const OutcomeLearner *learner,
                         const std::string &context, double influence) {
    require(context.empty() || serialization::valid_name(context), "Invalid learning context");
    require(std::isfinite(influence) && (!influence || learner),
            "Expected finite influence and a learner for nonzero influence");
    Ranking result;
    std::unordered_set<std::string_view> seen;
    std::vector<std::string> available;
    for (const auto &[name, utility] : utilities) {
        check_name(name, seen.insert(name).second);
        if (!utility) {
            result.excluded.push_back(name);
            continue;
        }
        require(std::isfinite(*utility), "Expected a finite utility");
        result.scores.push_back({name, 0, *utility, 0, {}});
        if (learner)
            available.push_back(name);
    }
    std::optional<Forecast> forecast;
    if (!available.empty())
        forecast = learner->forecast(context, available, false);
    for (auto &row : result.scores) {
        apply_prediction(row, forecast, influence);
        row.score = row.utility + row.learned;
        require(std::isfinite(row.score), "Action score overflow");
    }
    result.best = winner(result.scores);
    return result;
}

void Character::set_goal(Goal goal) {
    require(objectives.size() < goal_limit && identifier(goal.name) && valid(goal.priority) &&
            valid(goal.motivation) && valid(goal.progress) && goal.progress < 1);
    auto it = std::ranges::lower_bound(objectives, goal.name, {}, &Goal::name);
    require(it == objectives.end() || it->name != goal.name, "Duplicate goal name");
    objectives.insert(it, std::move(goal));
}

std::vector<Goal>::iterator Character::find_goal(std::string_view name) {
    auto it = std::ranges::lower_bound(objectives, name, {}, &Goal::name);
    require(it != objectives.end() && it->name == name, "Unknown goal name");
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
        require(identifier(link.first) && std::abs(link.second) <= 1,
                "Goal links require a valid name and alignment in [-1, 1]");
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
        require(name != previous, "Duplicate goal association");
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
    return ranked_scores(scores);
}

ActionEvaluation Character::evaluate_actions(const Decision &d, const std::vector<Action> &actions,
                                             const OutcomeLearner *learner,
                                             const std::string &context, double influence,
                                             bool explain,
                                             std::optional<std::string_view> other_id) const {
    require(context.empty() || serialization::valid_name(context), "Invalid learning context");
    require(!other_id || (identifier(*other_id) && *other_id != identity));
    require(
        valid(influence) && (!influence || (learning && learner)),
        "Influence must be in [0, 1] and requires learning and an OutcomeLearner when positive");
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
        const auto &action = *it;
        const bool unique =
            small ? std::ranges::find(actions.begin(), it, action.name, &Action::name) == it
                  : seen.insert(action.name).second;
        check_name(action.name, unique);
        for (double weight :
             {action.bias, action.self_preservation, action.cooperation, action.hesitation,
              action.avoidance, action.withdrawal, action.initiative, action.trust, action.affinity,
              action.familiarity, action.threat})
            require(std::abs(weight) <= 1, "Action bias and weights must be in [-1, 1]");
        if (action.other_id)
            require(identifier(*action.other_id) && *action.other_id != identity);
        else
            require(other_id || !social_weights(action), "Social weights require a target");
        if (!action.available) {
            if (!action.goals.empty())
                score_goals(action, nullptr, false);
            result.excluded.push_back(action.name);
        } else if (learner)
            available.push_back(action.name);
    }
    std::optional<Forecast> forecast;
    if (!available.empty())
        forecast = learner->forecast(context, available, false);
    result.scores.reserve(actions.size() - result.excluded.size());
    std::string_view previous;
    const Relationship *relationship = nullptr;
    double trust_value = 0, affinity_value = 0, familiarity_value = 0, threat_value = 0;
    for (const auto &action : actions) {
        if (!action.available)
            continue;
        auto &row = result.scores.emplace_back();
        row.name = action.name;
        row.bias = action.bias;
        row.self_preservation = action.self_preservation * d.self_preservation;
        row.cooperation = action.cooperation * d.cooperation;
        row.hesitation = action.hesitation * d.hesitation;
        row.avoidance = action.avoidance * d.avoidance;
        row.withdrawal = action.withdrawal * d.withdrawal;
        row.initiative = action.initiative * d.initiative;
        apply_prediction(row, forecast, influence);
        row.score = row.behavioral() + row.learned;
        if (!action.goals.empty()) {
            score_goals(action, &row, explain);
            row.score += row.goal_utility;
        }
        if ((!action.other_id && !other_id) || (!explain && !social_weights(action)))
            continue;
        const std::string_view key =
            action.other_id ? std::string_view(*action.other_id) : *other_id;
        if (key != previous) {
            previous = key;
            relationship = find_person(key);
            if (relationship) {
                trust_value = relationship->trust();
                affinity_value = relationship->affinity();
                familiarity_value = relationship->familiarity();
                threat_value = relationship->threat();
            }
        }
        if (!relationship && !explain)
            continue;
        const double trust = relationship ? action.trust * trust_value : 0;
        const double affinity = relationship ? action.affinity * affinity_value : 0;
        const double familiarity = relationship ? action.familiarity * familiarity_value : 0;
        const double threat = relationship ? action.threat * threat_value : 0;
        row.social_utility = std::clamp(trust + affinity + familiarity + threat, -1., 1.);
        row.score += row.social_utility;
        if (explain)
            row.social = std::make_shared<SocialContribution>(
                relationship ? *relationship : Relationship{std::string(key), {}, {}, {}, {}},
                trust, affinity, familiarity, threat);
    }
    result.best = winner(result.scores);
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

Decision Character::tendencies(const Appraisal &a, const Emotion &e) const {
    const auto &p = personality;
    const double composure = e.composure();
    constexpr double preservation_danger = .5, preservation_fear = .3, preservation_caution = .2;
    constexpr double anger_penalty = .3;
    constexpr double avoidance_preservation = .6, withdrawal_preservation = .4;
    constexpr double initiative_risk = .3, initiative_uncertainty = .2;
    const double preserve = unit(preservation_danger * a.danger + preservation_fear * e.fear +
                                 preservation_caution * p.caution);
    return {a,
            e,
            preserve,
            unit(.55 * p.affiliation + .3 * composure + .15 * std::max(e.valence, 0.) -
                 anger_penalty * e.anger),
            unit(.4 * a.uncertainty + .3 * e.fear + .3 * (1 - a.control)),
            unit(avoidance_preservation * preserve + .25 * e.fear + .15 * a.uncertainty),
            unit(withdrawal_preservation * preserve + .4 * e.distress + .2 * (1 - a.control)),
            unit(.4 * p.agency + .3 * a.control + .3 * composure - initiative_risk * preserve -
                 initiative_uncertainty * a.uncertainty)};
}
} // namespace semblance
