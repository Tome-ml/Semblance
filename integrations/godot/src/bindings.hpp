#pragma once

#include <semblance/semblance.hpp>
#include <godot_cpp/classes/resource.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>
#include <memory>
#include <stdexcept>

namespace godot {
namespace sim = semblance;

class SemblanceProfile : public Resource {
    GDCLASS(SemblanceProfile, Resource)

protected:
    static void _bind_methods();

private:
    static Dictionary defaults();
    Dictionary fields = defaults();
    Array names = fields.keys();
    void set_field(int index, const Variant &value);
    Variant get_field(int index) const;

public:
    std::unique_ptr<sim::Character> create(const std::string &id) const;
};

class SemblanceAction : public Resource {
    GDCLASS(SemblanceAction, Resource)

protected:
    static void _bind_methods();

private:
    static Dictionary defaults();
    Dictionary fields = defaults();
    Array names = fields.keys();
    void set_field(int index, const Variant &value);
    Variant get_field(int index) const;

public:
    sim::Action action() const;
};

class SemblanceGoal : public Resource {
    GDCLASS(SemblanceGoal, Resource)

protected:
    static void _bind_methods();

private:
    static Dictionary defaults();
    Dictionary fields = defaults();
    Array names = fields.keys();
    void set_field(int index, const Variant &value);
    Variant get_field(int index) const;

public:
    sim::Goal goal() const;
};

class SemblancePreferences : public RefCounted {
    GDCLASS(SemblancePreferences, RefCounted)

protected:
    static void _bind_methods();

private:
    std::unique_ptr<sim::Preferences> model;
    String error;
    sim::Preferences &preferences() const;

public:
    String get_last_error() const { return error; }
    bool configure(const Variant &categories, const Variant &retention);
    Dictionary predict();
    Dictionary observe(const Variant &choice);
    PackedByteArray save();
    bool restore(const Variant &data);
};

class SemblanceOutcomeLearner : public RefCounted {
    GDCLASS(SemblanceOutcomeLearner, RefCounted)

protected:
    static void _bind_methods();

private:
    friend class SemblanceAgent;
    std::shared_ptr<sim::Agent> owner;
    std::unique_ptr<sim::OutcomeLearner> model;
    String error;

public:
    sim::OutcomeLearner &learner() const;
    String get_last_error() const { return error; }
    bool configure(const Variant &choices, const Variant &limit, const Variant &decay);
    Dictionary predict(const Variant &context, const Variant &available);
    int64_t record(const Variant &choice, const Variant &consequence, const Variant &context);
    bool resolve(const Variant &token, const Variant &consequence);
    bool forget(const Variant &context);
    Array pending_feedback();
    PackedByteArray save();
    bool restore(const Variant &data);
};

class SemblanceAgent : public RefCounted {
    GDCLASS(SemblanceAgent, RefCounted)

protected:
    static void _bind_methods();

private:
    std::shared_ptr<sim::Agent> state;
    Ref<SemblanceOutcomeLearner> attached;
    String error;
    sim::Agent &agent() const;

public:
    String get_last_error() const { return error; }
    bool configure(const Variant &initial, const Variant &options);
    Ref<SemblanceOutcomeLearner> get_learner();
    static Dictionary evaluate_actions(const Variant &utilities, const Variant &options);
    Dictionary inspect();
    Variant get_value(const Variant &name);
    bool set_value(const Variant &name, const Variant &value);
    bool increment(const Variant &name, const Variant &delta);
    bool update(const Variant &assignments, const Variant &increments);
    bool observe(const Variant &label, const Variant &values, const Variant &position);
    Dictionary latest();
    Variant get_position();
    int64_t get_memory_limit();
    Array recall(const Variant &label);
    int64_t forget(const Variant &label);
    PackedByteArray save();
    bool restore(const Variant &data);
};

class SemblanceCharacter : public RefCounted {
    GDCLASS(SemblanceCharacter, RefCounted)

protected:
    static void _bind_methods();

private:
    std::unique_ptr<sim::Character> actor;
    String error;
    sim::Character &character() const;

public:
    String get_last_error() const { return error; }
    bool configure(const Variant &id, const Variant &profile);
    Dictionary respond(const Variant &event, const Variant &recall);
    Dictionary observe(const Variant &event);
    bool advance(const Variant &time, const Variant &options);
    Dictionary inspect();
    Array recent_experiences(const Variant &limit);
    Dictionary emotion_at(const Variant &time);
    Dictionary evaluate_actions(const Variant &decision, const Variant &actions,
                                const Variant &options);
    static Dictionary evaluate_batch(const Variant &requests, const Variant &best_only);
    bool set_goal(const Variant &goal);
    bool update_goal(const Variant &name, const Variant &changes);
    bool remove_goal(const Variant &name);
    bool interact(const Variant &event);
    Dictionary receive(const Variant &signal, const Variant &recall);
    Dictionary relationship(const Variant &id);
    bool forget_relationship(const Variant &id);
    Dictionary expectation(const Variant &label, const Variant &witnessed);
    Dictionary learn(const Variant &label, const Variant &adverse, const Variant &options);
    bool set_adaptation(const Variant &enabled);
    Dictionary adaptation_at(const Variant &label, const Variant &time, const Variant &danger);
    bool resolve_adaptation(const Variant &id, const Variant &time, const Variant &adverse);
    bool reset_adaptation(const Variant &label);
    PackedByteArray save();
    bool restore(const Variant &data);
};

namespace binding {
Dictionary fields(std::initializer_list<std::pair<const char *, Variant>> entries);
String string(const std::string &s);
std::string text(const String &value, const char *key, bool allow_empty);
std::string text(const Variant &v, const char *key, bool allow_empty = false);
double number(const Variant &v, const char *key);
int64_t integer(const Variant &v, const char *key);
bool flag(const Variant &v, const char *key);
Array array(const Variant &v, const char *key);
Dictionary dictionary(const Variant &v);
Dictionary input(const Variant &v, std::initializer_list<const char *> keys);
std::optional<double> optional(const Variant &v, const char *key);

template <class T> T &object(const Variant &v) {
    if (v.get_type() == Variant::OBJECT) {
        if (auto *ptr = Object::cast_to<T>(v.get_validated_object()))
            return *ptr;
    }
    throw std::invalid_argument("Expected a valid " +
                                std::string(String(T::get_class_static()).utf8().get_data()));
}

Dictionary personality(const sim::Personality &p);
Dictionary physiology(const sim::Profile &p);
Dictionary emotion(const sim::Emotion &e);
Dictionary decision(const sim::Decision &d);
Dictionary forecast(const sim::Forecast &prediction);
Dictionary preference(const sim::Preference &prediction);
Dictionary observation(const sim::Observation &event);
Dictionary evaluation(const sim::ActionEvaluation &result);
Dictionary evaluation(const sim::Ranking &result);
Dictionary relationship(const sim::Relationship &r);
Dictionary expectation(const sim::Expectation &e);
Dictionary adaptation(const sim::Adaptation &a);
Dictionary experience(const sim::Experience &e);
Dictionary inspect(const sim::CharacterState &state);
} // namespace binding
} // namespace godot
