#include "bindings.hpp"
#include <cstdio>
#include <godot_cpp/classes/editor_interface.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/gd_extension_manager.hpp>
#include <godot_cpp/classes/gd_script.hpp>
#include <godot_cpp/classes/script_editor.hpp>
#include <godot_cpp/godot.hpp>

namespace godot {
void SemblanceCharacter::_bind_methods() {
    ClassDB::bind_method(D_METHOD("get_last_error"), &SemblanceCharacter::get_last_error);
    ClassDB::bind_method(D_METHOD("configure", "character_id", "profile"),
                         &SemblanceCharacter::configure, DEFVAL(Variant()));
    ClassDB::bind_method(D_METHOD("respond", "experience", "recall"), &SemblanceCharacter::respond,
                         DEFVAL(true));
    ClassDB::bind_method(D_METHOD("observe", "experience"), &SemblanceCharacter::observe);
    ClassDB::bind_method(D_METHOD("advance", "time", "options"), &SemblanceCharacter::advance,
                         DEFVAL(Dictionary()));
    ClassDB::bind_method(D_METHOD("inspect"), &SemblanceCharacter::inspect);
    ClassDB::bind_method(D_METHOD("recent_experiences", "limit"),
                         &SemblanceCharacter::recent_experiences, DEFVAL(10));
    ClassDB::bind_method(D_METHOD("emotion_at", "time"), &SemblanceCharacter::emotion_at);
    ClassDB::bind_method(D_METHOD("evaluate_actions", "decision", "actions", "options"),
                         &SemblanceCharacter::evaluate_actions, DEFVAL(Dictionary()));
    ClassDB::bind_static_method(get_class_static(),
                                D_METHOD("evaluate_batch", "requests", "best_only"),
                                &SemblanceCharacter::evaluate_batch, DEFVAL(false));
    ClassDB::bind_method(D_METHOD("set_goal", "goal"), &SemblanceCharacter::set_goal);
    ClassDB::bind_method(D_METHOD("update_goal", "name", "changes"),
                         &SemblanceCharacter::update_goal);
    ClassDB::bind_method(D_METHOD("remove_goal", "name"), &SemblanceCharacter::remove_goal);
    ClassDB::bind_method(D_METHOD("interact", "event"), &SemblanceCharacter::interact);
    ClassDB::bind_method(D_METHOD("receive", "signal", "recall"), &SemblanceCharacter::receive,
                         DEFVAL(true));
    ClassDB::bind_method(D_METHOD("relationship", "other_id"), &SemblanceCharacter::relationship);
    ClassDB::bind_method(D_METHOD("forget_relationship", "other_id"),
                         &SemblanceCharacter::forget_relationship);
    ClassDB::bind_method(D_METHOD("expectation", "label", "witnessed"),
                         &SemblanceCharacter::expectation, DEFVAL(false));
    ClassDB::bind_method(D_METHOD("learn", "label", "adverse", "options"),
                         &SemblanceCharacter::learn, DEFVAL(Dictionary()));
    ClassDB::bind_method(D_METHOD("set_adaptation", "enabled"),
                         &SemblanceCharacter::set_adaptation);
    ClassDB::bind_method(D_METHOD("adaptation_at", "label", "time", "danger"),
                         &SemblanceCharacter::adaptation_at, DEFVAL(.5));
    ClassDB::bind_method(D_METHOD("resolve_adaptation", "event_id", "time", "adverse"),
                         &SemblanceCharacter::resolve_adaptation);
    ClassDB::bind_method(D_METHOD("reset_adaptation", "label"),
                         &SemblanceCharacter::reset_adaptation, DEFVAL(Variant()));
    ClassDB::bind_method(D_METHOD("save"), &SemblanceCharacter::save);
    ClassDB::bind_method(D_METHOD("restore", "snapshot"), &SemblanceCharacter::restore);
}

void SemblancePreferences::_bind_methods() {
    ClassDB::bind_method(D_METHOD("get_last_error"), &SemblancePreferences::get_last_error);
    ClassDB::bind_method(D_METHOD("configure", "categories", "retention"),
                         &SemblancePreferences::configure, DEFVAL(1.0));
    ClassDB::bind_method(D_METHOD("predict"), &SemblancePreferences::predict);
    ClassDB::bind_method(D_METHOD("observe", "choice"), &SemblancePreferences::observe);
    ClassDB::bind_method(D_METHOD("save"), &SemblancePreferences::save);
    ClassDB::bind_method(D_METHOD("restore", "snapshot"), &SemblancePreferences::restore);
}

void SemblanceOutcomeLearner::_bind_methods() {
    ClassDB::bind_method(D_METHOD("get_last_error"), &SemblanceOutcomeLearner::get_last_error);
    ClassDB::bind_method(D_METHOD("configure", "choices", "memory_limit", "decay"),
                         &SemblanceOutcomeLearner::configure, DEFVAL(32), DEFVAL(false));
    ClassDB::bind_method(D_METHOD("predict", "context", "available"),
                         &SemblanceOutcomeLearner::predict, DEFVAL(""), DEFVAL(Variant()));
    ClassDB::bind_method(D_METHOD("record", "choice", "consequence", "context"),
                         &SemblanceOutcomeLearner::record, DEFVAL(Variant()), DEFVAL(""));
    ClassDB::bind_method(D_METHOD("resolve", "token", "consequence"),
                         &SemblanceOutcomeLearner::resolve);
    ClassDB::bind_method(D_METHOD("forget", "context"), &SemblanceOutcomeLearner::forget,
                         DEFVAL(""));
    ClassDB::bind_method(D_METHOD("pending_feedback"), &SemblanceOutcomeLearner::pending_feedback);
    ClassDB::bind_method(D_METHOD("save"), &SemblanceOutcomeLearner::save);
    ClassDB::bind_method(D_METHOD("restore", "snapshot"), &SemblanceOutcomeLearner::restore);
}

void SemblanceAgent::_bind_methods() {
    ClassDB::bind_method(D_METHOD("get_last_error"), &SemblanceAgent::get_last_error);
    ClassDB::bind_method(D_METHOD("configure", "initial", "options"), &SemblanceAgent::configure,
                         DEFVAL(Dictionary()), DEFVAL(Dictionary()));
    ClassDB::bind_method(D_METHOD("get_learner"), &SemblanceAgent::get_learner);
    ClassDB::bind_static_method(get_class_static(),
                                D_METHOD("evaluate_actions", "utilities", "options"),
                                &SemblanceAgent::evaluate_actions, DEFVAL(Dictionary()));
    ClassDB::bind_method(D_METHOD("inspect"), &SemblanceAgent::inspect);
    ClassDB::bind_method(D_METHOD("get_value", "name"), &SemblanceAgent::get_value);
    ClassDB::bind_method(D_METHOD("set_value", "name", "value"), &SemblanceAgent::set_value);
    ClassDB::bind_method(D_METHOD("increment", "name", "delta"), &SemblanceAgent::increment);
    ClassDB::bind_method(D_METHOD("update", "assignments", "increments"), &SemblanceAgent::update,
                         DEFVAL(Dictionary()), DEFVAL(Dictionary()));
    ClassDB::bind_method(D_METHOD("observe", "label", "values", "position"),
                         &SemblanceAgent::observe, DEFVAL(Dictionary()), DEFVAL(Variant()));
    ClassDB::bind_method(D_METHOD("latest"), &SemblanceAgent::latest);
    ClassDB::bind_method(D_METHOD("get_position"), &SemblanceAgent::get_position);
    ClassDB::bind_method(D_METHOD("get_memory_limit"), &SemblanceAgent::get_memory_limit);
    ClassDB::bind_method(D_METHOD("recall", "label"), &SemblanceAgent::recall, DEFVAL(Variant()));
    ClassDB::bind_method(D_METHOD("forget", "label"), &SemblanceAgent::forget);
    ClassDB::bind_method(D_METHOD("save"), &SemblanceAgent::save);
    ClassDB::bind_method(D_METHOD("restore", "snapshot"), &SemblanceAgent::restore);
}

static void sync_import_docs() {
    if (!Engine::get_singleton()->is_editor_hint() ||
        !Engine::get_singleton()->has_singleton("EditorInterface"))
        return;
    auto *editor = EditorInterface::get_singleton()->get_script_editor();
    if (!editor)
        return;

    // Wait for the help worker without touching project docs (godotengine/godot#111645)
    Ref<GDScript> script;
    script.instantiate();
    ERR_FAIL_COND(script->reload() != OK);
    auto sync = Callable(editor, "clear_docs_from_script").bind(script);
    auto *extensions = GDExtensionManager::get_singleton();
    ERR_FAIL_COND(extensions->connect("extensions_reloaded", sync, Object::CONNECT_ONE_SHOT) != OK);
}

static void initialize(ModuleInitializationLevel level) try {
    if (level == MODULE_INITIALIZATION_LEVEL_EDITOR)
        return sync_import_docs();
    if (level != MODULE_INITIALIZATION_LEVEL_SCENE)
        return;
    GDREGISTER_CLASS(SemblanceProfile);
    GDREGISTER_CLASS(SemblanceAction);
    GDREGISTER_CLASS(SemblanceGoal);
    GDREGISTER_CLASS(SemblancePreferences);
    GDREGISTER_CLASS(SemblanceOutcomeLearner);
    GDREGISTER_CLASS(SemblanceAgent);
    GDREGISTER_CLASS(SemblanceCharacter);
} catch (...) {
    ERR_PRINT("Could not register Semblance classes");
}
} // namespace godot

extern "C" GDExtensionBool GDE_EXPORT
semblance_init(GDExtensionInterfaceGetProcAddress address, GDExtensionClassLibraryPtr library,
               GDExtensionInitialization *initialization) try {
    godot::GDExtensionBinding::InitObject extension(address, library, initialization);
    extension.register_initializer(godot::initialize);
    extension.set_minimum_library_initialization_level(godot::MODULE_INITIALIZATION_LEVEL_SCENE);
    return extension.init();
} catch (...) {
    std::fputs("ERROR: " SEMBLANCE_BUILD " initialization failed\n", stderr);
    return false;
}
