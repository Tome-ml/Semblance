#include "bindings.hpp"
#include <algorithm>
#include <cmath>

namespace godot::binding {
std::string text(const Variant &v, const char *key, bool allow_empty) {
    if (v.get_type() != Variant::STRING && v.get_type() != Variant::STRING_NAME)
        throw std::invalid_argument(std::string(key) + " must be a string");
    return text(String(v), key, allow_empty);
}

std::string text(const String &value, const char *key, bool allow_empty) {
    if (!allow_empty && value.strip_edges().is_empty())
        throw std::invalid_argument(std::string(key) + " cannot be blank");
    for (char32_t c : std::u32string_view(value.ptr(), value.length()))
        if (!c || (c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff)
            throw std::invalid_argument(std::string(key) + " must be Unicode text without nulls");
    auto bytes = value.utf8();
    return {bytes.get_data(), static_cast<size_t>(bytes.length())};
}

double number(const Variant &v, const char *key) {
    if (v.get_type() == Variant::INT) {
        const int64_t integer = v;
        const double x = static_cast<double>(integer);
        if (x >= 0x1p63 || static_cast<int64_t>(x) != integer)
            throw std::invalid_argument(std::string(key) + " loses precision as a double");
        return x;
    }
    if (v.get_type() == Variant::FLOAT && std::isfinite(double(v)))
        return v;
    throw std::invalid_argument(std::string(key) + " must be a finite number");
}

int64_t integer(const Variant &v, const char *key) {
    if (v.get_type() != Variant::INT || int64_t(v) < 0)
        throw std::invalid_argument(std::string(key) + " must be a nonnegative integer");
    return v;
}

bool flag(const Variant &v, const char *key) {
    if (v.get_type() != Variant::BOOL)
        throw std::invalid_argument(std::string(key) + " must be boolean");
    return v;
}

Array array(const Variant &v, const char *key) {
    if (v.get_type() != Variant::ARRAY)
        throw std::invalid_argument(std::string(key) + " must be an Array");
    return v;
}

Dictionary dictionary(const Variant &v) {
    if (v.get_type() != Variant::DICTIONARY)
        throw std::invalid_argument("Expected a Dictionary");
    return v;
}

Dictionary input(const Variant &v, std::initializer_list<const char *> keys) {
    Dictionary data = dictionary(v);
    for (const Variant &key : data.keys()) {
        if (key.get_type() != Variant::STRING && key.get_type() != Variant::STRING_NAME)
            throw std::invalid_argument("Expected string keys");
        const String name = key;
        std::u32string_view field(name.ptr(), name.length());
        if (std::ranges::none_of(keys,
                                 [&](std::string_view k) { return std::ranges::equal(field, k); }))
            throw std::invalid_argument("Unknown field: " + text(key, "key"));
    }
    return data;
}

std::optional<double> optional(const Variant &v, const char *key) {
    if (v.get_type() == Variant::NIL)
        return {};
    return number(v, key);
}
} // namespace godot::binding

namespace godot {
using namespace binding;
namespace {
void properties(const StringName &type, const Dictionary &defaults, const Dictionary &ranges = {}) {
    int index = 0;
    for (const Variant &key : defaults.keys()) {
        PropertyInfo info(defaults[key].get_type(), key);
        if (ranges.has(key)) {
            info.hint = PROPERTY_HINT_RANGE;
            info.hint_string = ranges[key];
        }
        ClassDB::add_property(type, info, "_set_field", "_get_field", index++);
    }
}
} // namespace

Dictionary SemblanceProfile::defaults() {
    auto d = personality({});
    d.merge(physiology({}));
    d["physiology_enabled"] = false;
    d["learning"] = false;
    d["recall_outcomes"] = true;
    d["adaptation"] = false;
    d["memory_limit"] = 0;
    d["relationship_limit"] = 64;
    return d;
}

void SemblanceProfile::_bind_methods() {
    ClassDB::bind_method(D_METHOD("_set_field", "index", "value"), &SemblanceProfile::set_field);
    ClassDB::bind_method(D_METHOD("_get_field", "index"), &SemblanceProfile::get_field);
    properties(get_class_static(), defaults(),
               binding::fields({{"agency", "0,1,0.01"},
                                {"affiliation", "0,1,0.01"},
                                {"caution", "0,1,0.01"},
                                {"social_susceptibility", "0,1,0.01"},
                                {"relationship_limit", "1,64,1"},
                                {"resting", "0,0.5,0.01"},
                                {"sensitivity", "0.25,2,0.01"},
                                {"coupling", "0,0.2,0.01"},
                                {"onset", "1,600,0.1"},
                                {"recovery", "1,600,0.1"},
                                {"strain", "1,600,0.1"},
                                {"physical", "1,600,0.1"}}));
}

void SemblanceProfile::set_field(int index, const Variant &value) {
    ERR_FAIL_INDEX(index, names.size());
    fields[names[index]] = value;
    emit_changed();
}

Variant SemblanceProfile::get_field(int index) const {
    ERR_FAIL_INDEX_V(index, names.size(), Variant());
    return fields[names[index]];
}

std::unique_ptr<sim::Character> SemblanceProfile::create(const std::string &id) const {
    auto n = [&](const char *key) { return number(fields[key], key); };
    sim::Personality traits{n("valence_sensitivity"),
                            n("arousal_sensitivity"),
                            n("half_life"),
                            n("agency"),
                            n("affiliation"),
                            n("caution"),
                            n("social_susceptibility")};
    std::optional<sim::Profile> body;
    if (flag(fields["physiology_enabled"], "physiology_enabled"))
        body = sim::Profile{n("resting"), n("sensitivity"), n("onset"),   n("recovery"),
                            n("strain"),  n("physical"),    n("coupling")};
    return std::make_unique<sim::Character>(
        id, traits, flag(fields["learning"], "learning"),
        integer(fields["memory_limit"], "memory_limit"), body,
        flag(fields["recall_outcomes"], "recall_outcomes"),
        integer(fields["relationship_limit"], "relationship_limit"),
        flag(fields["adaptation"], "adaptation"));
}

Dictionary SemblanceAction::defaults() {
    return binding::fields({{"name", ""},
                            {"available", true},
                            {"bias", 0.0},
                            {"self_preservation", 0.0},
                            {"cooperation", 0.0},
                            {"hesitation", 0.0},
                            {"avoidance", 0.0},
                            {"withdrawal", 0.0},
                            {"initiative", 0.0},
                            {"goals", Dictionary()},
                            {"other_id", ""},
                            {"trust", 0.0},
                            {"affinity", 0.0},
                            {"familiarity", 0.0},
                            {"threat", 0.0}});
}

void SemblanceAction::_bind_methods() {
    ClassDB::bind_method(D_METHOD("_set_field", "index", "value"), &SemblanceAction::set_field);
    ClassDB::bind_method(D_METHOD("_get_field", "index"), &SemblanceAction::get_field);
    auto d = defaults();
    Dictionary ranges;
    for (const Variant &key : d.keys())
        if (d[key].get_type() == Variant::FLOAT)
            ranges[key] = "-1,1,0.01";
    properties(get_class_static(), d, ranges);
}

void SemblanceAction::set_field(int index, const Variant &value) {
    ERR_FAIL_INDEX(index, names.size());
    fields[names[index]] = value;
    emit_changed();
}

Variant SemblanceAction::get_field(int index) const {
    ERR_FAIL_INDEX_V(index, names.size(), Variant());
    return fields[names[index]];
}

sim::Action SemblanceAction::action() const {
    auto n = [&](const char *key) { return number(fields[key], key); };
    sim::Action a{text(fields["name"], "action name", true),
                  n("bias"),
                  n("self_preservation"),
                  n("cooperation"),
                  n("hesitation"),
                  n("avoidance"),
                  n("withdrawal"),
                  n("initiative"),
                  flag(fields["available"], "available"),
                  {},
                  {},
                  n("trust"),
                  n("affinity"),
                  n("familiarity"),
                  n("threat")};
    auto target = text(fields["other_id"], "other_id", true);
    if (!target.empty())
        a.other_id = std::move(target);
    if (fields["goals"].get_type() != Variant::DICTIONARY)
        throw std::invalid_argument("Expected goal names mapped to alignments");
    const Dictionary goals = fields["goals"];
    for (const Variant &key : goals.keys())
        a.goals.emplace_back(text(key, "goal"), number(goals[key], "alignment"));
    return a;
}

Dictionary SemblanceGoal::defaults() {
    return binding::fields({{"name", ""},
                            {"priority", 1.0},
                            {"motivation", 1.0},
                            {"progress", 0.0},
                            {"active", true}});
}

void SemblanceGoal::_bind_methods() {
    ClassDB::bind_method(D_METHOD("_set_field", "index", "value"), &SemblanceGoal::set_field);
    ClassDB::bind_method(D_METHOD("_get_field", "index"), &SemblanceGoal::get_field);
    properties(
        get_class_static(), defaults(),
        binding::fields(
            {{"priority", "0,1,0.01"}, {"motivation", "0,1,0.01"}, {"progress", "0,1,0.01"}}));
}

void SemblanceGoal::set_field(int index, const Variant &value) {
    ERR_FAIL_INDEX(index, names.size());
    fields[names[index]] = value;
    emit_changed();
}

Variant SemblanceGoal::get_field(int index) const {
    ERR_FAIL_INDEX_V(index, names.size(), Variant());
    return fields[names[index]];
}

sim::Goal SemblanceGoal::goal() const {
    return {text(fields["name"], "goal name"), number(fields["priority"], "priority"),
            number(fields["motivation"], "motivation"), number(fields["progress"], "progress"),
            flag(fields["active"], "active")};
}
} // namespace godot
