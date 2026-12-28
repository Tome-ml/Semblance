#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace semblance {

struct Personality {
    double valence_sensitivity = 1, arousal_sensitivity = 1, half_life = 60;
    double agency = .5, affiliation = .5, caution = .5, social_susceptibility = .5;
};

struct Emotion {
    double valence = 0, arousal = 0, fear = 0, anger = 0, distress = 0;
    double composure() const { return 1 - (fear + anger + distress + arousal) / 4; }
};

struct Appraisal {
    double control, uncertainty, familiarity, remembered_adversity, danger;
    double outcome_support = 0, expected_consequence = 0;
    double gain(bool arousal = false) const {
        double habituation = familiarity;
        if (arousal && expected_consequence < 0) {
            habituation += expected_consequence;
            if (habituation < 0)
                habituation = 0;
        }
        return 1 + .3 * danger + .2 * uncertainty - .25 * (habituation - remembered_adversity);
    }
};

struct Decision {
    Appraisal appraisal;
    Emotion emotion;
    double self_preservation, cooperation, hesitation, avoidance, withdrawal, initiative;
};

struct Goal {
    std::string name;
    double priority = 1, motivation = 1, progress = 0;
    bool active = true;
    double effective_priority() const {
        return active ? priority * motivation * (1 - progress) : 0;
    }
};

struct GoalUpdate {
    std::optional<double> priority, motivation, progress;
    std::optional<bool> active;
};

struct GoalContribution {
    std::string name;
    double effective_priority, alignment, contribution;
};

struct Interaction {
    double time;
    std::string event_id, other_id;
    std::optional<double> benefit, reliability, harm;
    std::optional<std::string> recipient_id;
    double weight = 1;
};

struct Relationship {
    struct Evidence {
        uint64_t count = 0;
        double exposure = 0, reliability = 0, reliability_weight = 0, benefit = 0,
               benefit_weight = 0, harm = 0, harm_weight = 0;
    };
    std::string other_id;
    std::optional<double> last_time;
    Evidence direct, witnessed;
    std::optional<std::string> last_witnessed_recipient;
    double familiarity() const;
    double trust() const;
    double affinity() const;
    double threat() const;
};

struct SocialContribution {
    Relationship relationship;
    double trust, affinity, familiarity, threat;
};

struct Action {
    std::string name;
    double bias = 0, self_preservation = 0, cooperation = 0, hesitation = 0, avoidance = 0,
           withdrawal = 0, initiative = 0;
    bool available = true;
    std::vector<std::pair<std::string, double>> goals;
    std::optional<std::string> other_id;
    double trust = 0, affinity = 0, familiarity = 0, threat = 0;
};

struct ActionScore {
    std::string name;
    double score, bias, self_preservation, cooperation, hesitation, avoidance, withdrawal,
        initiative, learned;
    std::optional<double> probability;
    double goal_utility = 0;
    std::vector<GoalContribution> goals;
    double social_utility = 0;
    std::shared_ptr<const SocialContribution> social;
    double behavioral() const {
        return bias + self_preservation + cooperation + hesitation + avoidance + withdrawal +
               initiative;
    }
};

struct ActionEvaluation {
    std::optional<std::string> best;
    std::vector<ActionScore> scores;
    std::vector<std::string> excluded;
    std::vector<ActionScore> ranked() const;
};

struct Expectation {
    double adverse = 0, support = 0;
    uint64_t observations = 0;
    bool consistent() const {
        return observations < (1ULL << 53) && adverse >= 0 && adverse <= support &&
               support <= observations;
    }
    double probability() const {
        const double p = (adverse + 1) / (support + 2);
        return p == 1 ? 1 - 1 / (support + 2) : p;
    }
    double uncertainty() const;
    double influence() const { return (2 * probability() - 1) * support / (support + 2); }
    Expectation updated(bool outcome, double retention = 1, double weight = 1) const;
};

struct Experience {
    double time;
    std::string label;
    double valence, arousal;
    std::optional<bool> outcome = {};
    double control = .5, uncertainty = .5, danger = 0, weight = 1;
    std::optional<double> stimulus = {};
    std::optional<double> consequence = {};
    std::string location = {}, other_id = {};
    uint64_t adaptation_id = 0;
};

struct Adaptation {
    std::string label;
    uint64_t observations = 0;
    std::optional<uint64_t> pending_id;
    double tendency = 0, retention = 1, baseline = 0, effective = 0;
    bool enabled = false;
    double contribution() const { return effective - baseline; }
};

enum class Expression { alarm, reassurance, ambiguity };

struct SocialSignal {
    double time;
    std::string event, source, recipient;
    Expression expression;
    double intensity;
    bool use_trust = false;
};

struct Profile {
    double resting = .08, sensitivity = 1, onset = 15, recovery = 60, strain = 90, physical = 40,
           coupling = .1;
    static Profile individual(std::string_view id);
};

struct Measurement {
    double time;
    std::string context;
    double excess;
    bool independent = false, contaminated = false, followup = false;
};

struct Physiology {
    Profile profile;
    double acute = 0, strain = 0, peak = 0, demand = 0;
    std::optional<double> time, exertion;
    double activation() const {
        return 1 - (1 - profile.resting) * (1 - acute) * (1 - exertion.value_or(0));
    }
    double recovered() const { return peak ? 1 - acute / peak : 1; }
};

struct Performance {
    double load, motor_stability, attention_stability, latency_cost;
};
Performance performance(const Personality &, const Appraisal &, const Emotion &, double proficiency,
                        double resilience, double pressure, double expectation = 0,
                        const std::optional<Physiology> &body = {});

// String seeds reproduce Python random sequences
class Random {
    std::array<uint32_t, 624> words;
    size_t cursor = words.size();
    uint32_t next();
    double gamma(double shape);

public:
    explicit Random(std::string_view seed);
    double uniform(double low = 0, double high = 1);
    double beta(double a, double b);
    double triangular(double radius);
};

struct Forecast {
    std::map<std::string, double> probabilities, evidence;
    std::map<std::string, std::optional<double>> expected;
    uint64_t observations = 0;
    std::optional<std::string> previous;
    std::optional<double> feedback;
    double entropy() const;
};

class OutcomeLearner {
    struct Trace {
        uint64_t count = 0, when = 0;
        std::map<std::string, uint64_t> transitions;
        double support = 0, gain = 0, losses = 0, harm = 0;
        std::optional<double> latest;
        void update(double value, double retention);
    };
    struct Context {
        std::map<std::string, Trace> traces;
        uint64_t n = 0, repeats = 0, run = 0, token = 0;
        std::string previous;
        std::optional<double> feedback;
    };
    std::vector<std::string> choices;
    size_t limit;
    bool decay;
    uint64_t token = 0;
    std::map<std::string, Context> contexts;
    std::map<uint64_t, std::pair<std::string, std::string>> pending;
    friend class Character;
    double max_support(uint64_t count) const;
    Forecast forecast(const std::string &context, const std::vector<std::string> &available,
                      bool details) const;
    void validate_record(const std::string &choice, std::optional<double> value) const;
    void commit(const std::string &choice, std::optional<double> value, const std::string &context);

public:
    explicit OutcomeLearner(std::vector<std::string> choices, size_t memory_limit = 32,
                            bool decay = false);
    Forecast predict(const std::string &context = {}) const { return predict(context, choices); }
    Forecast predict(const std::string &context, const std::vector<std::string> &available) const;
    uint64_t record(const std::string &choice, std::optional<double> consequence = {},
                    const std::string &context = {});
    void resolve(uint64_t observation, double consequence);
    std::string save() const;
    static OutcomeLearner restore(std::string_view data);
};

class Character {
public:
    Character(std::string id, Personality traits = {}, bool learning = false,
              size_t memory_limit = 0, std::optional<Profile> body = {},
              bool recall_outcomes = true, size_t relationship_limit = 64, bool adaptation = false);
    void set_adaptation(bool enabled) { adapting = enabled; }
    Adaptation adaptation_at(std::string_view label, double time, double danger = .5) const;
    void resolve_adaptation(uint64_t event_id, double time, bool adverse);
    void reset_adaptation(std::optional<std::string_view> label = {});
    const Personality &traits() const { return personality; }
    const std::string &id() const { return identity; }
    const std::optional<Physiology> &body() const { return physiology; }
    const std::deque<Experience> &memory() const { return history; }
    uint64_t experience_count() const { return count; }
    const std::vector<Goal> &goals() const { return objectives; }
    void set_goal(Goal);
    void update_goal(std::string_view name, GoalUpdate);
    void remove_goal(std::string_view name);
    bool interact(const Interaction &);
    Relationship relationship(std::string_view other_id) const;
    void forget_relationship(std::string_view other_id);
    Emotion emotion_at(double time, double recovery_rate = 1) const;
    void advance(double time, double recovery_rate = 1, double demand = 0,
                 std::optional<double> body_demand = {}, std::optional<double> exertion = {});
    void advance_body(double time, double demand = 0, std::optional<double> exertion = {});
    void reset_body(double time);
    std::optional<Expectation> measure(const Measurement &);
    Expectation expectation(const std::string &label, bool witnessed = false) const;
    Expectation learn(const std::string &label, bool adverse, bool witnessed = false,
                      double retention = 1, double weight = 1);
    std::pair<double, double> context(const std::string &key, double now, double demand);
    Decision tendencies(const Appraisal &, const Emotion &) const;
    Decision respond(const Experience &, bool recall = true, std::optional<Expectation> prior = {});
    Decision respond_choice(const Experience &, OutcomeLearner &, double influence);
    ActionEvaluation evaluate_actions(const Decision &, const std::vector<Action> &,
                                      const OutcomeLearner *learner = nullptr,
                                      const std::string &context = {}, double influence = 0,
                                      bool explain = false,
                                      std::optional<std::string_view> other_id = {}) const;
    Emotion observe(const Experience &);
    std::optional<Decision> receive(const SocialSignal &, bool recall = true,
                                    std::optional<Expectation> prior = {});
    std::string save() const;
    static Character restore(std::string_view data);

private:
    std::string identity;
    Personality personality;
    bool learning, recall_outcomes, adapting;
    size_t limit;
    uint64_t count = 0;
    Emotion emotion;
    std::optional<double> time;
    std::optional<Physiology> physiology;
    std::string body_context;
    std::optional<double> last_sample, social_time;
    std::optional<Measurement> pending;
    std::deque<Measurement> samples;
    double social_load = 0;
    std::deque<Experience> history;
    std::deque<std::string> received;
    struct Trace {
        std::string key;
        double time, amount, impact;
    };
    struct EventTrace : Trace {
        double evidence = 0, feeling = 0;
        std::string location, other_id;
    };
    std::vector<EventTrace> traces;
    std::vector<size_t> trace_order;
    std::deque<Trace> places, signals;
    static constexpr size_t social_limit = 64;
    size_t capacity;
    std::optional<double> last_interaction;
    std::vector<Relationship> people;
    std::vector<std::string> interactions;
    static bool identifier(std::string_view);
    const Relationship *find_person(std::string_view) const;
    std::array<std::map<std::string, Expectation>, 2> beliefs;
    static constexpr size_t goal_limit = 64;
    std::vector<Goal> objectives;
    std::vector<Goal>::iterator find_goal(std::string_view);
    void score_goals(const Action &, ActionScore *, bool explain) const;
    struct ResponseTrace {
        std::string label;
        uint64_t event_id = 0, observations = 0;
        double time = 0, tendency = 0, pending = 0, learned_at = 0;
        double retention(double now) const;
    };
    static constexpr size_t adaptation_limit = 32;
    static constexpr uint64_t max_id = (1ULL << 53) - 1;
    uint64_t last_id = 0;
    double adaptation_time = 0;
    std::vector<ResponseTrace> responses;
    const ResponseTrace *response(std::string_view label) const;
    void adapt(std::string label, uint64_t event_id, double now, double weight,
               std::optional<bool> adverse);
    void cue(double, double familiarity, double influence);
    static bool valid_context(std::string_view);
    static void validate(const Profile &);
    static void validate(const Experience &);
    Appraisal appraise(const Experience &, const Expectation &, double mass, double impact,
                       double evidence, double feeling);
    Emotion record(const Experience &, const Expectation &, Appraisal *, bool recall);
};

struct Preference {
    std::vector<double> probabilities;
    uint64_t observations;
    double evidence;
    double uncertainty(size_t choice) const;
    double majority_lower_bound(size_t choice) const;
};

class Preferences {
    std::vector<double> weights;
    uint64_t observations = 0;
    double retention;

public:
    explicit Preferences(size_t categories, double retention = 1);
    double discount() const { return retention; }
    Preference predict() const;
    Preference observe(size_t choice);
    std::string save() const;
    static Preferences restore(std::string_view data);
};

} // namespace semblance
