extends Node

var checks := 0
var failures := 0


func check(ok: bool):
    checks += 1
    if not ok:
        failures += 1
        push_error("Semblance check %d failed" % checks)


func round_trip(resource: Resource) -> Resource:
    var path := "user://" + resource.get_class() + ".tres"
    check(ResourceSaver.save(resource, path) == OK)
    return ResourceLoader.load(path, "", ResourceLoader.CACHE_MODE_IGNORE)


func independent_learning(reference: PackedStringArray):
    var routes := SemblanceOutcomeLearner.new()
    var packed := PackedStringArray(["bridge", "tunnel", "ferry"])
    check(routes.configure(packed, 2, true))
    packed[0] = "changed"
    check(routes.predict().probabilities.has("bridge"))
    var open := PackedStringArray(["bridge", "tunnel"])
    var forecast := routes.predict("rush", open)
    check(forecast.probabilities.bridge == 0.5 and forecast.expected.bridge == null)
    check(routes.predict("rush", []).is_empty() and not routes.get_last_error().is_empty())
    var token := routes.record("tunnel", null, "rush")
    var expired := routes.record("bridge", null, "practice")
    check(routes.forget("practice") and not routes.forget("practice"))
    check(routes.get_last_error().is_empty())
    var pending := FileAccess.get_file_as_bytes("res://routes.bin")
    check(routes.save() == pending)
    check(not routes.resolve(expired, 1) and routes.save() == pending)
    check(routes.pending_feedback() == [{"token": token, "choice": "tunnel", "context": "rush"}])
    var copy := SemblanceOutcomeLearner.new()
    check(copy.restore(pending))
    check(copy.record("tunnel", 1.01, "rush") == 0 and copy.save() == pending)
    check(copy.resolve(token, 0.75))
    check(copy.predict("rush").feedback == 0.75)
    check(copy.record("bridge", -0.25, "rush") == 3)
    forecast = copy.predict("rush", open)
    check(abs(forecast.probabilities.tunnel - reference[3].to_float()) < 1e-12)
    check(forecast.expected.tunnel == reference[4].to_float() and forecast.evidence.tunnel == 1)
    check(copy.save() == FileAccess.get_file_as_bytes("res://resolved.bin"))
    check(routes.save() == pending)
    for bad in [["a", " "], ["a", "\u3000"], ["a", "a"], "move", {"a": 1}]:
        check(not routes.configure(bad) and routes.save() == pending)
    check(routes.predict("", "bridge").is_empty())
    check(routes.record("bridge", null, "\u00a0") == 0 and routes.save() == pending)
    check(routes.configure(["\u00e9", "e\u0301"]) and routes.record("\u00e9", 0, "\u591c") == 1)
    check(copy.restore(routes.save()) and copy.predict("\u591c").previous == "\u00e9")

    var modes := SemblancePreferences.new()
    check(modes.predict().is_empty() and not modes.get_last_error().is_empty())
    check(modes.configure(2, 0.5))
    var prior := modes.observe(1)
    check(prior.observations == 0 and prior.probabilities == PackedFloat64Array([0.5, 0.5]))
    var saved := FileAccess.get_file_as_bytes("res://modes.bin")
    check(modes.save() == saved)
    check(not modes.configure(1) and not modes.configure(2, NAN))
    check(modes.observe(true).is_empty() and modes.observe(2).is_empty())
    check(not modes.restore(pending) and modes.save() == saved)
    modes = SemblancePreferences.new()
    check(modes.restore(saved))
    var prediction := modes.predict()
    check(prediction.observations == 1 and prediction.probabilities[1] == 2.0 / 3)
    check(prediction.uncertainty[1] > 0 and prediction.majority_lower_bound[0] == 0)
    check(modes.observe(0) == prediction and modes.predict().evidence == 1.5)
    check(modes.save() == FileAccess.get_file_as_bytes("res://discounted.bin"))


func host_actions(reference: PackedStringArray):
    var tied := SemblanceAgent.evaluate_actions({"z": -5, "locked": null, "a": -5})
    check(tied.best == "z" and tied.ranked == PackedStringArray(["z", "a"]))
    check(tied.scores[0].probability == null and tied.excluded == PackedStringArray(["locked"]))
    check(SemblanceAgent.evaluate_actions({}).best == null)
    check(SemblanceAgent.evaluate_actions({"locked": null}).scores.is_empty())
    var routes := SemblanceOutcomeLearner.new()
    var original := FileAccess.get_file_as_bytes("res://resolved.bin")
    check(routes.restore(original))
    var utilities := {&"tunnel": 12, "ferry": null, "bridge": 6}
    utilities.make_read_only()
    var options := {"learner": routes, "context": "rush"}
    var neutral := SemblanceAgent.evaluate_actions(utilities, options)
    check(neutral.scores[0].learned == 0 and neutral.scores[0].score == 12)
    options.influence = -2
    options.make_read_only()
    var result := SemblanceAgent.evaluate_actions(utilities, options)
    var row: Dictionary = result.scores[0]
    check(result.best == "tunnel" and result.ranked == PackedStringArray(["tunnel", "bridge"]))
    check(row.name == "tunnel" and row.utility == 12 and row.learned < 0)
    check(abs(row.probability - reference[3].to_float()) < 1e-12)
    check(abs(row.score - reference[5].to_float()) < 1e-12)
    check(SemblanceAgent.evaluate_actions({"bridge": 0, "other": null}, options).best == "bridge")
    for bad in [[], {"": 1}, {1: 2}, {"bridge": INF}, {"bridge": false}, {"unknown": 1}]:
        check(SemblanceAgent.evaluate_actions(bad, options).has("error"))
    for bad in [{"learner": null}, {"context": 1}, {"influence": 1}, {"influence": NAN},
                {"learner": SemblanceOutcomeLearner.new()}, {"other_id": "Ada"}]:
        check(SemblanceAgent.evaluate_actions(utilities, bad).has("error"))
    check(routes.save() == original)


func generic_agent():
    var depot := SemblanceAgent.new()
    check(not depot.observe("early") and not depot.get_last_error().is_empty())
    check(depot.configure() and depot.get_learner() == null)
    check(depot.get_memory_limit() == 1 and depot.latest().is_empty())
    check(depot.get_position() == null and depot.get_last_error().is_empty())
    check(depot.observe("pause") and depot.save() == FileAccess.get_file_as_bytes("res://idle.bin"))
    check(depot.restore(depot.save()) and depot.latest().label == "pause")

    var source := SemblanceOutcomeLearner.new()
    var original := FileAccess.get_file_as_bytes("res://resolved.bin")
    check(source.restore(original))
    var initial := {"credit": -8, "stock": 2}
    var options := {"bounds": {"stock": [0, 10]}, "memory_limit": 2, "learner": source}
    check(depot.configure(initial, options))
    initial.stock = 0
    options.bounds.stock[1] = 3
    var model := depot.get_learner()
    check(model == depot.get_learner() and model != source)
    check(not model.configure(["x", "y"]) and not model.restore(original))
    var token := model.record("ferry", null, "night")
    check(source.save() == original and token > 0)
    var values := {"stock": 5}
    check(depot.observe("order", values, 7))
    values.stock = 9
    check(depot.get_value("stock") == 2 and depot.latest()["values"].stock == 5)
    check(depot.observe("arrival", {"cost": -4}))
    check(depot.latest().position == null and depot.get_position() == 7)
    var history := depot.recall("order")
    check(history.size() == 1 and history[0].position == 7)
    history[0]["values"].clear()
    check(depot.update({"stock": 7}, {"credit": -4}))
    var state := depot.inspect()
    check(state.stock == 7 and state.credit == -12)
    state.clear()
    var stored := FileAccess.get_file_as_bytes("res://depot.bin")
    check(depot.save() == stored)
    check(depot.get_value("missing") == null and not depot.get_last_error().is_empty())
    check(not depot.update({"credit": 1}, {"stock": 4}))
    check(not depot.update({"credit": 1}, {"credit": 1}))
    check(not depot.increment("stock", true) and not depot.set_value("stock", INF))
    check(not depot.update({"stock": 3, "unknown": 0}) and not depot.update([], {}))
    check(not depot.observe("late", {}, 6) and not depot.observe("bad", {}, NAN))
    check(not depot.observe("", {}) and not depot.observe("bad", {"x": false}))
    check(not depot.observe("bad", {1: 2}) and not depot.observe("bad", {"x": 9007199254740993}))
    check(not depot.configure({"x": 1}, {"bounds": {"x": [0]}}))
    check(not depot.configure({"x": 1}, {"bounds": {"x": [0, true]}}))
    check(not depot.configure({"x": 1}, {"bounds": {"y": [0, 1]}}))
    check(not depot.configure({"\u3000": 1}) and not depot.configure({"x": "1"}))
    var named := SemblanceAgent.new()
    var key := "\u00e4".repeat(128)
    check(named.configure({key: 1}) and named.observe(key, {key: 2}))
    check(named.restore(named.save()) and named.recall(key)[0]["values"][key] == 2)
    check(named.set_value(key, -9007199254740994))
    check(not named.set_value(key, -9007199254740993))
    check(not named.set_value(key, 9223372036854775807))
    check(named.get_value(key) == -9007199254740994)
    check(not depot.configure({}, {"learner": null}) and not depot.configure({}, {"extra": 0}))
    check(not depot.configure({}, {"memory_limit": 0}) and not depot.restore(stored.slice(1)))
    check(not depot.restore(original) and depot.save() == stored and depot.get_learner() == model)

    var damaged := stored.duplicate()
    damaged[-1] ^= 1
    check(not depot.restore(damaged) and depot.get_learner() == model)
    check(model.pending_feedback().back().token == token and depot.save() == stored)
    check(depot.restore(stored) and depot.get_learner() != model)
    check(model.resolve(token, 1) and depot.save() == stored)
    model = depot.get_learner()
    check(model.resolve(token, -0.5) and not model.resolve(token, -0.5))
    check(depot.observe("order", {}, 7) and depot.increment("stock", -1))
    check(depot.save() == FileAccess.get_file_as_bytes("res://delivered.bin"))
    check(depot.recall().size() == 2 and depot.recall("order").size() == 1)
    check(depot.forget("order") == 1 and depot.latest().label == "arrival")
    check(depot.forget("arrival") == 1 and depot.latest().is_empty())
    check(depot.restore(depot.save()) and depot.get_position() == 7)
    check(not depot.observe("late", {}, 6) and depot.set_value("stock", 10))
    check(depot.get_value("stock") == 10 and not depot.increment("stock", 1))
    model = depot.get_learner()
    var weak: WeakRef = weakref(depot)
    depot = null
    check(weak.get_ref() == null and model.predict("night").feedback == -0.5)
    for i in range(25):
        var instance := SemblanceAgent.new()
        check(instance.restore(stored) and instance.get_learner().resolve(token, 0))
        check(instance.configure() and instance.get_learner() == null)


func _ready():
    var reference := FileAccess.get_file_as_string("res://reference.txt").strip_edges().split("\n")
    if reference.size() != 6:
        push_error("Missing or invalid native reference")
        get_tree().quit(1)
        return
    for value in reference.slice(1):
        if not value.is_valid_float():
            push_error("Invalid native reference value")
            get_tree().quit(1)
            return
    independent_learning(reference)
    host_actions(reference)
    generic_agent()
    for type in ["SemblanceProfile", "SemblanceAction", "SemblanceGoal",
                 "SemblanceOutcomeLearner", "SemblancePreferences", "SemblanceCharacter",
                 "SemblanceAgent"]:
        check(ClassDB.can_instantiate(type))
    var saved_profile: SemblanceProfile = get_meta("profile")
    check(saved_profile.caution == 0.7 and saved_profile.half_life == 60.0)
    var profile := SemblanceProfile.new()
    check(profile.caution == 0.5 and profile.half_life == 60.0)
    check(not profile.learning and not profile.adaptation and profile.recall_outcomes)
    profile.caution = 0.7
    profile.learning = true
    profile.physiology_enabled = true
    profile.adaptation = true
    profile.memory_limit = 8
    var guard := SemblanceCharacter.new()
    var other := SemblanceCharacter.new()
    check(guard.inspect().is_empty() and not guard.get_last_error().is_empty())
    check(guard.configure("guard", round_trip(profile)))
    check(guard.get_last_error().is_empty())
    check(other.configure("other", profile))
    profile.caution = 0.1
    check(other.inspect().personality.caution == 0.7)
    var untouched := other.save()

    var goal := SemblanceGoal.new()
    goal.name = "watch"
    goal.priority = 0.8
    check(guard.set_goal(round_trip(goal)))
    var encounter := {"time": 1, "event_id": "arrival", "other_id": "Ada",
                      "benefit": 0.4, "reliability": 0.8}
    check(guard.interact(encounter))
    check(not guard.interact(encounter) and guard.get_last_error().is_empty())
    check(guard.relationship("Ada").direct.count == 1)
    var response := guard.respond({"time": 2, "label": "bell", "valence": -0.2,
                                   "arousal": 0.6, "danger": 0.4, "adaptation_id": 1})
    var state := guard.inspect()
    check(state.emotion == response.emotion and state.physiology.time == 2)
    check(state.goals[0].priority == 0.8 and guard.recent_experiences(1)[0].label == "bell")
    check(guard.adaptation_at("bell", 2).pending_id == 1)
    state.goals.clear()
    check(guard.inspect().goals.size() == 1 and other.save() == untouched)

    var wait_action := SemblanceAction.new()
    wait_action.name = "wait"
    wait_action.self_preservation = 0.6
    wait_action.goals = {"watch": 0.4}
    wait_action.trust = 0.25
    var ask := SemblanceAction.new()
    ask.name = "ask"
    var leave := SemblanceAction.new()
    leave.name = "leave"
    leave.available = false
    var actions := [round_trip(wait_action), ask, leave]
    var learner := SemblanceOutcomeLearner.new()
    check(learner.configure(["wait", "ask"]))
    check(learner.predict("", PackedStringArray(["ask"])).probabilities.ask == 1.0)
    check(guard.evaluate_actions(response, [ask], {"influence": 0.1}).is_empty())
    var options := {"learner": learner, "context": "gate", "influence": 0.2, "other_id": "Ada"}
    var before := guard.save()
    var plain := guard.evaluate_actions(response, actions, options)
    options.explain = true
    var result := guard.evaluate_actions(response, actions, options)
    check(result.best == reference[0] and result.best == plain.best)
    var score: Dictionary = result.scores[0]
    check(abs(score.score - reference[1].to_float()) < 1e-12)
    check(score.score == plain.scores[0].score and not plain.scores[0].has("social"))
    check(score.goals[0].name == "watch" and score.social.relationship.other_id == "Ada")
    check(result.excluded == PackedStringArray(["leave"]) and result.ranked[0] == result.best)
    var first := {"character": guard, "decision": response, "actions": actions, "options": options}
    var second := {"character": other, "decision": response, "actions": actions,
                   "options": {"other_id": "Ada"}}
    var requests := [first, second]
    requests.make_read_only()
    second.make_read_only()
    var batch := SemblanceCharacter.evaluate_batch(requests)
    check(batch.results[0] == result)
    check(batch.results[1] == other.evaluate_actions(response, actions, second.options))
    check(SemblanceCharacter.evaluate_batch([second, first], true).results ==
           [batch.results[1].best, result.best])
    check(SemblanceCharacter.evaluate_batch([first, {}]).has("error"))
    leave.available = true
    var tied := guard.evaluate_actions(response, [leave, ask])
    check(tied.best == "leave" and tied.ranked == PackedStringArray(["leave", "ask"]))
    check(guard.evaluate_actions(response, []).best == null)
    check(guard.get_last_error().is_empty())
    check(SemblanceCharacter.evaluate_batch([]).results.is_empty())
    check(SemblanceCharacter.evaluate_batch([{"character": null}]).has("error"))
    check(SemblanceCharacter.evaluate_batch([second], 1).has("error"))
    check(guard.evaluate_actions(response, [ask], {"learner": null}).is_empty())
    check(guard.evaluate_actions(response, [ask], {"other_id": "guard"}).is_empty())
    check(guard.evaluate_actions(response, [ask], {"explain": 1}).is_empty())
    var marked := SemblanceAction.new()
    marked.name = String.chr(0xfeff) + ask.name
    var names := PackedStringArray([marked.name, ask.name])
    check(guard.evaluate_actions(response, [marked, ask]).ranked == names)
    var distinct := SemblanceOutcomeLearner.new()
    check(distinct.configure(names))
    check(distinct.restore(distinct.save()))
    check(distinct.predict().probabilities.has_all(names))
    check(guard.save() == before and other.save() == untouched)
    check(learner.pending_feedback().is_empty())

    var choice := "ask" if result.best == "wait" else "wait"
    var token := learner.record(choice, null, "gate")
    var pending := learner.save()
    check(pending == FileAccess.get_file_as_bytes("res://learner.bin"))
    var resumed := SemblanceOutcomeLearner.new()
    check(resumed.restore(pending))
    check(resumed.pending_feedback()[0].choice == choice)
    check(not resumed.resolve(token, NAN) and not resumed.resolve(999, 0.1))
    check(not resumed.resolve(true, 0.5))
    check(not resumed.get_last_error().is_empty())
    check(resumed.save() == pending and resumed.get_last_error().is_empty())
    check(not resumed.configure(["ask", "ask"]) and resumed.save() == pending)
    check(not resumed.restore(before) and resumed.save() == pending)
    check(resumed.resolve(token, 0.5) and not resumed.resolve(token, 0.5))
    check(resumed.predict("gate").feedback == 0.5 and learner.save() == pending)

    check(before == FileAccess.get_file_as_bytes("res://character.bin"))
    var restored := SemblanceCharacter.new()
    check(restored.restore(before))
    for actor in [guard, restored]:
        check(not actor.resolve_adaptation(1, 9007199254740993, true))
        check(not actor.advance(9223372036854775807))
        check(actor.save() == before)
        check(actor.resolve_adaptation(1, 3, true))
        check(not actor.resolve_adaptation(1, 3, false))
        check(actor.advance(5) and actor.advance(5))
        var next: Dictionary = actor.respond({"time": 6, "label": "bell", "valence": -0.2,
                                             "arousal": 0.6})
        check(abs(next.self_preservation - reference[2].to_float()) < 1e-12)
        check(actor.save() == FileAccess.get_file_as_bytes("res://continued.bin"))
    check(guard.save() == restored.save())
    check(restored.advance(9007199254740994))
    check(restored.inspect().time == 9007199254740994)
    var external := FileAccess.get_file_as_bytes("res://embedded-null.bin")
    check(restored.restore(external))
    check(restored.inspect().is_empty() and not restored.get_last_error().is_empty())
    check(restored.save() == external)
    before = guard.save()
    check(not guard.configure("", profile))
    check(not guard.configure("guard", goal))
    check(not guard.configure("guard", SemblanceAction.new()))
    profile.relationship_limit = 0
    check(not guard.configure("other", profile))
    check(not guard.advance(4) and not guard.set_goal(null))
    check(not guard.restore(before.slice(0, -1)) and not guard.restore(pending))
    for bad in [null, {}, {"time": 4, "label": "late"}, {"time": 7, "label": "x", "weight": INF},
                {"time": true, "label": "x"}, {"time": 7, "label": "x", "unknown": 0}]:
        check(guard.respond(bad).is_empty() and not guard.get_last_error().is_empty())
    for bad in [[ask, ask], [null], [goal], [wait_action]]:
        check(guard.evaluate_actions(response, bad).is_empty())
        check(not guard.get_last_error().is_empty())
    check(not guard.interact({"time": 7, "event_id": "self", "other_id": "guard"}))
    var invalid := SemblanceAction.new()
    invalid.name = "invalid"
    invalid.bias = INF
    check(guard.evaluate_actions(response, [invalid]).is_empty())
    check(guard.receive({"time": 7, "event": "alert", "source": "Ada",
                              "recipient": "guard", "expression": "alarm", "intensity": 1.1}).is_empty())
    check(guard.save() == before)

    var changes := {"progress": 0.5}
    changes.make_read_only()
    check(guard.update_goal("watch", changes))
    check(guard.remove_goal("watch") and guard.inspect().goals.is_empty())
    var signal_data := {"time": 7, "source": "Ada", "recipient": "guard",
                        "event": "alert", "expression": "alarm", "intensity": 0.5, "use_trust": true}
    check(not guard.receive(signal_data).is_empty())
    check(guard.receive(signal_data).is_empty() and guard.get_last_error().is_empty())
    check(guard.forget_relationship("Ada"))
    check(guard.learn("alarm", true) == guard.expectation("alarm"))
    check(guard.reset_adaptation("bell") and guard.set_adaptation(false))
    check(guard.observe({"time": 8, "label": "quiet"}) == guard.emotion_at(8))
    var neutral := SemblanceCharacter.new()
    check(neutral.configure("idle"))
    check(not neutral.inspect().learning)
    check(neutral.evaluate_actions(response, [ask], options).is_empty())
    check(neutral.inspect().experience_count == 0)
    check(neutral.restore(FileAccess.get_file_as_bytes("res://neutral.bin")))
    check(neutral.inspect().character_id == "idle")
    var bounded := SemblanceProfile.new()
    bounded.memory_limit = 1
    check(neutral.configure("Åda", bounded))
    for label in ["arrive", "wait"]:
        check(not neutral.observe({"time": 0, "label": label}).is_empty())
    check(neutral.inspect().retained == 1 and neutral.recent_experiences()[0].label == "wait")
    check(neutral.inspect().character_id == "Åda")
    for i in range(500):
        var instance := SemblanceCharacter.new()
        check(instance.configure(str(i)))
        check(instance.restore(before) and instance.save() == before)
    first.clear()
    options.clear()
    guard = null
    learner = null
    check(score.goals[0].name == "watch" and batch.results[0].best == result.best)
    if failures:
        get_tree().quit(1)
        return
    var mode := "debug" if OS.is_debug_build() else "release"
    if OS.has_feature("editor"):
        mode = "editor"
    print("Semblance checks passed ", mode, " ", checks)
    get_tree().quit(0)
