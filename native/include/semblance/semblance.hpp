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
        constexpr double danger_gain = .3, uncertainty_gain = .2, habituation_discount = .25;
        return 1 + danger_gain * danger + uncertainty_gain * uncertainty -
               habituation_discount * (habituation - remembered_adversity);
    }
};

// Tendencies describe the character's response before the host selects an action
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

// Behavior includes bias, and the learned term is probability times influence
// Goal and social totals are each clamped to [-1, 1]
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

struct ExperienceSource;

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
    std::shared_ptr<const ExperienceSource> source = {};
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

// Replay needs the original signal and prior, even after appraisal
struct ExperienceSource {
    std::optional<SocialSignal> signal;
    std::optional<Expectation> prior;
    bool implicit_support = false;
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

// String seeds match Python's random.Random sequence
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

// The latest feedback stays separate from expected until the next choice in this context
struct Forecast {
    std::map<std::string, double> probabilities, evidence;
    std::map<std::string, std::optional<double>> expected;
    uint64_t observations = 0;
    std::optional<std::string> previous;
    std::optional<double> feedback;
    double entropy() const;
};

struct Ranking;
// Missing utilities exclude actions and ties follow input order
using Utilities = std::vector<std::pair<std::string, std::optional<double>>>;

class OutcomeLearner {
    friend struct StateAccess;
    friend class Agent;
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
    bool portable = false;
    uint64_t token = 0;
    std::map<std::string, Context> contexts;
    std::map<uint64_t, std::pair<std::string, std::string>> pending;
    friend class Character;
    friend Ranking evaluate_actions(const Utilities &, const OutcomeLearner *, const std::string &,
                                    double);
    double max_support(uint64_t count) const;
    OutcomeLearner(std::vector<std::string>, size_t, bool decay, bool restoring);
    void validate_portable() const;
    void validate_context(const std::string &) const;
    std::string_view snapshot_revision() const;
    Forecast forecast(const std::string &context, const std::vector<std::string> &available,
                      bool details) const;
    void validate_record(const std::string &choice, std::optional<double> value) const;
    void commit(const std::string &choice, std::optional<double> value, const std::string &context);

public:
    explicit OutcomeLearner(std::vector<std::string> choices, size_t memory_limit = 32,
                            bool decay = false);
    Forecast predict(const std::string &context = {}) const { return predict(context, choices); }
    Forecast predict(const std::string &context, const std::vector<std::string> &available) const;
    // Omit the consequence for delayed feedback, then resolve the returned token once
    // Feedback in [-1, 1] must arrive before the token or its context expires
    uint64_t record(const std::string &choice, std::optional<double> consequence = {},
                    const std::string &context = {});
    void resolve(uint64_t observation, double consequence);
    // Forget the context and expire its tokens without renumbering later records
    bool forget(const std::string &context = {});
    // Pending tokens map to (context, choice) in recording order
    std::map<uint64_t, std::pair<std::string, std::string>> pending_feedback() const {
        return pending;
    }
    std::string save() const;
    static OutcomeLearner restore(std::string_view data);
};

struct UtilityScore {
    std::string name;
    double score, utility, learned;
    std::optional<double> probability;
};

struct Ranking {
    std::optional<std::string> best;
    std::vector<UtilityScore> scores;
    std::vector<std::string> excluded;
    std::vector<UtilityScore> ranked() const;
};

// Rank host utilities without recording a choice or requiring a Character
Ranking evaluate_actions(const Utilities &utilities, const OutcomeLearner *learner = nullptr,
                         const std::string &context = {}, double influence = 0);

using NamedValues = std::vector<std::pair<std::string, double>>;

struct Observation {
    std::string label;
    NamedValues values = {};
    std::optional<double> position = {};
};

class Agent {
public:
    using Bounds = std::map<std::string, std::pair<double, double>>;
    explicit Agent(const NamedValues &initial = {}, Bounds bounds = {},
                   std::optional<OutcomeLearner> learner = {}, size_t memory_limit = 1);
    double get(const std::string &name) const;
    void set(const std::string &name, double value) { update({{name, value}}); }
    void increment(const std::string &name, double delta) { update({}, {{name, delta}}); }
    // Each dimension may appear once across both lists
    // Any failed change leaves the whole state intact
    void update(const NamedValues &assignments, const NamedValues &increments = {});
    std::map<std::string, double> inspect() const { return state; }
    // Observations leave named values and the learner unchanged
    // Explicit positions must be nondecreasing and ties follow call order
    void observe(Observation event);
    const std::optional<Observation> &latest() const { return last; }
    size_t memory_limit() const { return limit; }
    std::vector<Observation> recall(std::optional<std::string_view> label = {}) const;
    // Removing observations leaves the last explicit position and learner intact
    size_t forget(std::string label);
    std::optional<double> position() const { return cursor; }
    // Borrow the agent's own copy, or nullptr if no learner was supplied
    OutcomeLearner *learner() { return model ? &*model : nullptr; }
    const OutcomeLearner *learner() const { return model ? &*model : nullptr; }
    std::string save() const;
    static Agent restore(std::string_view data);

private:
    std::map<std::string, double> state;
    Bounds bounds;
    size_t limit;
    std::deque<Observation> earlier;
    std::optional<Observation> last;
    std::optional<double> cursor;
    std::optional<OutcomeLearner> model;
    void validate(const std::string &name, double value) const;
};

// Detached state with times in simulation seconds
struct CharacterState {
    std::string character_id;
    Personality personality;
    std::optional<double> time;
    Emotion emotion;
    std::optional<Physiology> physiology;
    std::string body_context;
    std::optional<double> last_sample;
    std::optional<Measurement> pending;
    bool learning, recall_outcomes;
    uint64_t experience_count;
    size_t retained, memory_limit;
    std::optional<Experience> latest;
    std::vector<std::string> contexts;
    std::vector<Goal> goals;
    std::vector<Relationship> relationships;
    size_t relationship_limit;
    std::optional<double> last_interaction, last_signal;
    std::map<std::pair<std::string, bool>, Expectation> expectations;
    bool adaptation_enabled;
    double adaptation_time;
    uint64_t last_adaptation_id;
    std::vector<Adaptation> adaptations;
};

class Character {
    friend struct StateAccess;

public:
    // A memory limit of zero retains all experiences
    // Experimental adaptation is independent of learning
    Character(std::string id, Personality traits = {}, bool learning = false,
              size_t memory_limit = 0, std::optional<Profile> body = {},
              bool recall_outcomes = true, size_t relationship_limit = relationship_capacity,
              bool adaptation = false);
    // Inspection leaves simulation time unchanged
    // Adaptations use danger 0.5 at the later of the emotion and adaptation clocks
    CharacterState inspect() const;
    void set_adaptation(bool enabled) { adapting = enabled; }
    // Call before respond to inspect the cue with only prior evidence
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
    // Submit experiences in time order with strictly increasing IDs for tagged cues
    // For tagged cues, false means confirmed safety and an omitted outcome awaits feedback
    Decision respond(const Experience &, bool recall = true, std::optional<Expectation> prior = {});
    Decision respond_choice(const Experience &, OutcomeLearner &, double influence);
    // Scores follow input order and the first tied action wins
    // Set explain for individual goal and relationship contributions
    ActionEvaluation evaluate_actions(const Decision &, const std::vector<Action> &,
                                      const OutcomeLearner *learner = nullptr,
                                      const std::string &context = {}, double influence = 0,
                                      bool explain = false,
                                      std::optional<std::string_view> other_id = {}) const;
    Emotion observe(const Experience &);
    std::optional<Decision> receive(const SocialSignal &, bool recall = true,
                                    std::optional<Expectation> prior = {});
    std::string save() const;
    // Python and C++ snapshots include pending adaptation but exclude external learners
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
    static constexpr size_t relationship_capacity = 64;
    static constexpr size_t interaction_limit = 64;
    static constexpr size_t cue_limit = 64;
    static constexpr size_t place_limit = 32;
    size_t capacity;
    std::optional<double> last_interaction;
    std::vector<Relationship> people;
    std::vector<std::string> interactions;
    const Relationship *find_person(std::string_view) const;
    std::array<std::map<std::string, Expectation>, 2> beliefs;
    std::map<std::string, Expectation> measurements;
    Expectation measurement_prior(const std::string &) const;
    bool separate_measurements() const;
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
    // An SA01 import can restart adaptation IDs within an existing history
    uint64_t import_count = 0, import_id = 0;
    uint64_t last_id = 0;
    double adaptation_time = 0;
    std::vector<ResponseTrace> responses;
    const ResponseTrace *response(std::string_view label) const;
    void adapt(std::string label, uint64_t event_id, double now, double weight,
               std::optional<bool> adverse);
    std::optional<Expectation> measure_sample(const Measurement &, Expectation *, bool *);
    void advance_profile(double, double, std::optional<double>, std::optional<double>);
    void cue(double, double familiarity, double influence);
    static bool valid_context(std::string_view);
    static void validate(const Profile &);
    static void validate(const Experience &);
    Appraisal appraise(const Experience &, const Expectation &, double mass, double impact,
                       double evidence, double feeling);
    Emotion record(const Experience &, std::optional<Expectation>, Appraisal *, bool recall);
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
