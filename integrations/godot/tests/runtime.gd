extends SceneTree


func round_trip(resource: Resource) -> Resource:
    var path := "res://" + resource.get_class() + ".tres"
    assert(ResourceSaver.save(resource, path) == OK)
    return ResourceLoader.load(path, "", ResourceLoader.CACHE_MODE_IGNORE)


func _initialize():
    if not OS.is_debug_build():
        quit(1)
        return

    var reference := FileAccess.get_file_as_string("res://reference.txt").split("\n")
    var profile := SemblanceProfile.new()
    assert(profile.caution == 0.5 and profile.half_life == 60.0)
    assert(not profile.learning and not profile.adaptation and profile.recall_outcomes)
    profile.caution = 0.7
    profile.learning = true
    profile.physiology_enabled = true
    profile.adaptation = true
    profile.memory_limit = 8
    var guard := SemblanceCharacter.new()
    var other := SemblanceCharacter.new()
    assert(guard.inspect().is_empty() and not guard.get_last_error().is_empty())
    assert(guard.configure("guard", round_trip(profile)))
    assert(other.configure("other", profile))
    profile.caution = 0.1
    assert(other.inspect().personality.caution == 0.7)
    var untouched := other.save()

    var goal := SemblanceGoal.new()
    goal.name = "watch"
    goal.priority = 0.8
    assert(guard.set_goal(round_trip(goal)))
    var encounter := {"time": 1, "event_id": "arrival", "other_id": "Ada",
                      "benefit": 0.4, "reliability": 0.8}
    assert(guard.interact(encounter))
    assert(not guard.interact(encounter) and guard.get_last_error().is_empty())
    assert(guard.relationship("Ada").direct.count == 1)
    var response := guard.respond({"time": 2, "label": "bell", "valence": -0.2,
                                   "arousal": 0.6, "danger": 0.4, "adaptation_id": 1})
    var state := guard.inspect()
    assert(state.emotion == response.emotion and state.physiology.time == 2)
    assert(state.goals[0].priority == 0.8 and guard.recent_experiences(1)[0].label == "bell")
    assert(guard.adaptation_at("bell", 2).pending_id == 1)
    state.goals.clear()
    assert(guard.inspect().goals.size() == 1 and other.save() == untouched)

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
    assert(learner.configure(["wait", "ask"]))
    assert(learner.predict("", PackedStringArray(["ask"])).probabilities.ask == 1.0)
    assert(guard.evaluate_actions(response, [ask], {"influence": 0.1}).is_empty())
    var options := {"learner": learner, "context": "gate", "influence": 0.2, "other_id": "Ada"}
    var before := guard.save()
    var plain := guard.evaluate_actions(response, actions, options)
    options.explain = true
    var result := guard.evaluate_actions(response, actions, options)
    assert(result.best == reference[0] and result.best == plain.best)
    var score: Dictionary = result.scores[0]
    assert(abs(score.score - reference[1].to_float()) < 1e-12)
    assert(score.score == plain.scores[0].score and not plain.scores[0].has("social"))
    assert(score.goals[0].name == "watch" and score.social.relationship.other_id == "Ada")
    assert(result.excluded == PackedStringArray(["leave"]) and result.ranked[0] == result.best)
    var first := {"character": guard, "decision": response, "actions": actions, "options": options}
    var second := {"character": other, "decision": response, "actions": actions,
                   "options": {"other_id": "Ada"}}
    var requests := [first, second]
    requests.make_read_only()
    var batch := SemblanceCharacter.evaluate_batch(requests)
    assert(batch.results[0] == result)
    assert(batch.results[1] == other.evaluate_actions(response, actions, second.options))
    assert(SemblanceCharacter.evaluate_batch([second, first], true).results ==
           [batch.results[1].best, result.best])
    assert(SemblanceCharacter.evaluate_batch([first, {}]).has("error"))
    leave.available = true
    var tied := guard.evaluate_actions(response, [leave, ask])
    assert(tied.best == "leave" and tied.ranked == PackedStringArray(["leave", "ask"]))
    assert(guard.evaluate_actions(response, []).best == null)
    var marked := SemblanceAction.new()
    marked.name = String.chr(0xfeff) + ask.name
    var names := PackedStringArray([marked.name, ask.name])
    assert(guard.evaluate_actions(response, [marked, ask]).ranked == names)
    var distinct := SemblanceOutcomeLearner.new()
    assert(distinct.configure(names))
    assert(distinct.restore(distinct.save()))
    assert(distinct.predict().probabilities.has_all(names))
    assert(guard.save() == before and other.save() == untouched)
    assert(learner.pending_feedback().is_empty())

    var choice := "ask" if result.best == "wait" else "wait"
    var token := learner.record(choice, null, "gate")
    var pending := learner.save()
    assert(pending == FileAccess.get_file_as_bytes("res://learner.bin"))
    var resumed := SemblanceOutcomeLearner.new()
    assert(resumed.restore(pending))
    assert(resumed.pending_feedback()[0].choice == choice)
    assert(not resumed.resolve(token, NAN) and not resumed.resolve(999, 0.1))
    assert(not resumed.restore(before) and resumed.save() == pending)
    assert(resumed.resolve(token, 0.5) and not resumed.resolve(token, 0.5))
    assert(resumed.predict("gate").feedback == 0.5 and learner.save() == pending)

    assert(before == FileAccess.get_file_as_bytes("res://character.bin"))
    var restored := SemblanceCharacter.new()
    assert(restored.restore(before))
    for actor in [guard, restored]:
        assert(not actor.resolve_adaptation(1, 9007199254740993, true))
        assert(not actor.advance(9223372036854775807))
        assert(actor.save() == before)
        assert(actor.resolve_adaptation(1, 3, true))
        assert(not actor.resolve_adaptation(1, 3, false))
        assert(actor.advance(5) and actor.advance(5))
        var next: Dictionary = actor.respond({"time": 6, "label": "bell", "valence": -0.2,
                                             "arousal": 0.6})
        assert(abs(next.self_preservation - reference[2].to_float()) < 1e-12)
        assert(actor.save() == FileAccess.get_file_as_bytes("res://continued.bin"))
    assert(guard.save() == restored.save())
    assert(restored.advance(9007199254740994))
    assert(restored.inspect().time == 9007199254740994)
    var external := FileAccess.get_file_as_bytes("res://embedded-null.bin")
    assert(restored.restore(external))
    assert(restored.inspect().is_empty() and not restored.get_last_error().is_empty())
    assert(restored.save() == external)
    before = guard.save()
    assert(not guard.configure("", profile))
    profile.relationship_limit = 0
    assert(not guard.configure("other", profile))
    assert(not guard.advance(4) and not guard.set_goal(null))
    assert(not guard.restore(before.slice(0, -1)) and not guard.restore(pending))
    for bad in [null, {}, {"time": 4, "label": "late"}, {"time": 7, "label": "x", "weight": INF},
                {"time": true, "label": "x"}, {"time": 7, "label": "x", "unknown": 0}]:
        assert(guard.respond(bad).is_empty() and not guard.get_last_error().is_empty())
    for bad in [[ask, ask], [null], [goal], [wait_action]]:
        assert(guard.evaluate_actions(response, bad).is_empty())
        assert(not guard.get_last_error().is_empty())
    assert(not guard.interact({"time": 7, "event_id": "self", "other_id": "guard"}))
    var invalid := SemblanceAction.new()
    invalid.name = "invalid"
    invalid.bias = INF
    assert(guard.evaluate_actions(response, [invalid]).is_empty())
    assert(guard.receive({"time": 7, "event": "alert", "source": "Ada",
                              "recipient": "guard", "expression": "alarm", "intensity": 1.1}).is_empty())
    assert(guard.save() == before)

    assert(guard.update_goal("watch", {"progress": 0.5}))
    assert(guard.remove_goal("watch") and guard.inspect().goals.is_empty())
    var signal_data := {"time": 7, "source": "Ada", "recipient": "guard",
                        "event": "alert", "expression": "alarm", "intensity": 0.5, "use_trust": true}
    assert(not guard.receive(signal_data).is_empty())
    assert(guard.receive(signal_data).is_empty() and guard.get_last_error().is_empty())
    assert(guard.forget_relationship("Ada"))
    assert(guard.learn("alarm", true) == guard.expectation("alarm"))
    assert(guard.reset_adaptation("bell") and guard.set_adaptation(false))
    assert(guard.observe({"time": 8, "label": "quiet"}) == guard.emotion_at(8))
    for i in range(500):
        var instance := SemblanceCharacter.new()
        assert(instance.configure(str(i)))
        assert(instance.restore(before) and instance.save() == before)
    first.clear()
    options.clear()
    guard = null
    learner = null
    assert(score.goals[0].name == "watch" and batch.results[0].best == result.best)
    print("Semblance checks passed")
    quit(0)
