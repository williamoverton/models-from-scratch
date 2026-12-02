"""Resolve a double-cast performer's costume by character, never by performer alone."""

from itertools import product
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


_SHOWS = (
    "Thu matinee",
    "Thu evening",
    "Fri matinee",
    "Fri evening",
    "Sat matinee",
    "Sat evening",
)
_ACTORS = ("Aya", "Bex", "Cal", "Dev", "Eli", "Fay", "Gio", "Hal")
_ROLES = (
    "Archivist",
    "Baker",
    "Captain",
    "Courier",
    "Guard",
    "Host",
    "Judge",
    "Miner",
    "Poet",
    "Sailor",
    "Tailor",
    "Warden",
)
_LOOKS = (
    "linen jacket",
    "blue cloak",
    "red sash",
    "piped vest",
    "grey coat",
    "tweed cap",
    "felt bonnet",
    "suede gloves",
)
_SLOTS = ("L1", "L2", "L3", "R1", "R2", "R3", "Bay A", "Bay B")


def _fixtures():
    rng = Random("doubled-role costume plot")
    specs = rng.sample(list(product(_SHOWS, _ACTORS, range(1, 11), _ROLES)), 720)
    scope_sizes = [1, 2] * (len(specs) // 2)
    rng.shuffle(scope_sizes)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 6 * len(specs)))
    tickets, casting, plot, rack, cues, targets = {}, {}, {}, {}, {}, {}
    for (show, actor, scene, role), size in zip(specs, scope_sizes):
        ticket, cast, plot_ref, cue, first, second = (
            f"{next(refs):06X}" for _ in range(6)
        )
        other = rng.choice([name for name in _ROLES if name != role])
        roles = [role, other]
        rng.shuffle(roles)
        in_scene = roles if size == 2 else [role]
        looks = rng.sample(_LOOKS, 2)
        slots = rng.sample(_SLOTS, 2)
        tickets[ticket] = {
            "show": show,
            "actor": actor,
            "scene": scene,
            "cast": cast,
            "plot": plot_ref,
        }
        casting[cast] = {
            "show": show,
            "actor": actor,
            "scene": scene,
            "roles": ", ".join(in_scene),
            "doubling": ", ".join(roles),
            "count": len(in_scene),
        }
        if size == 1:
            casting[cast]["role"] = role
        plot[plot_ref] = {}
        for character, look, slot, storage in zip(roles, looks, slots, (first, second)):
            if character not in in_scene:
                continue
            plot[plot_ref][character] = {
                "role": character,
                "look": look,
                "slot": slot,
                "scan": storage,
            }
            rack[storage] = {
                "look": look,
                "slot": slot if rng.randrange(4) else slots[1 - slots.index(slot)],
            }
        cues[cue] = {
            "show": show,
            "scene": scene,
            "side": rng.choice(("wing L", "wing R", "crossover")),
            "call": rng.choice(("standby", "at bell", "after blackout", "at entrance")),
        }
        targets[ticket] = (rng.choice(in_scene), cue)
    return tickets, casting, plot, rack, cues, targets


_TICKETS, _CAST, _PLOT, _RACK, _CUES, _TARGETS = _fixtures()


def _ticket(sheet):
    return _TICKETS[sheet]


def _cast(casting):
    return _CAST[casting]


def _plot(plot, role):
    return _PLOT[plot][role]


def _rack(scan):
    return _RACK[scan]


def _cue(cue):
    return _CUES[cue]


def _cases(view):
    def cases(rng, count):
        pool = {}
        for sheet, row in _TICKETS.items():
            cast = _cast(row["cast"])
            if (view == "unique" and cast["count"] != 1) or (
                view == "ambiguous" and cast["count"] != 2
            ):
                continue
            role, cue = _TARGETS[sheet]
            planned = _plot(row["plot"], role)
            scope = (row["show"], row["actor"], row["scene"])
            details = {
                "cast": (cast["roles"], cast["doubling"]),
                "cue": tuple(_cue(cue).values()),
                "plot": (role, planned["look"], planned["slot"]),
            }
            signature = (
                *scope,
                *details.get(
                    view, (cast["roles"], role, planned["look"], planned["slot"])
                ),
            )
            if view == "ambiguous":
                signature = (*scope, cast["roles"], cast["doubling"])
            pool.setdefault(signature, []).append(sheet)
        for signature in rng.sample(list(pool), count):
            sheet = rng.choice(pool[signature])
            row = _TICKETS[sheet]
            role, cue = _TARGETS[sheet]
            planned = _plot(row["plot"], role)
            seen = _rack(planned["scan"])
            yield {
                "sheet": sheet,
                "show": row["show"],
                "actor": row["actor"],
                "scene": row["scene"],
                "casting": row["cast"],
                "plot_ref": row["plot"],
                "role": role,
                "cue": cue,
                "match": "agrees"
                if (seen["look"], seen["slot"]) == (planned["look"], planned["slot"])
                else "differs",
            }

    return cases


_CONTEXT = Call("ticket", save_as="ticket", sheet="{sheet}")
_CAST_READ = Call("cast", save_as="cast", casting="{ticket.cast}")
_EXACT = Call("plot", save_as="look", plot="{ticket.plot}", role="{role}")
_LOOK = "{look.role}: {look.look}, preset at {look.slot}."
_ASK = "{cast.actor} has two roles in this scene: {cast.roles}. Which character's costume do you mean?"
_BY_ACTOR = User(
    (
        "What costume does {actor} need in scene {scene} on {show}? Change card {sheet}.",
        "Use {sheet} for {show}, scene {scene}. I'm looking for {actor}'s costume for that scene.",
        "For {actor} in scene {scene} at {show}, which costume goes out? The card is {sheet}.",
    )
)

SCHEMA = Schema(
    id="theater_costume_plot_role_double",
    offer_all_tools=True,
    tools=(
        Tool(
            "ticket",
            ("read_costume_change_card", "lookup_actor_scene_card"),
            (
                "Get the show, performer, scene and scoped cast/plot refs from a change card.",
                "Locate casting and costume plot records for this performance scene.",
            ),
            (Parameter(("sheet", "change_card")),),
        ),
        Tool(
            "cast",
            ("read_scene_cast", "list_character_assignments"),
            (
                "Read an actor's double and which exact characters occur in this scene.",
                "List the scoped character roles and the performer's full doubling.",
            ),
            (Parameter(("casting", "cast_ref")),),
        ),
        Tool(
            "plot",
            ("read_character_costume", "lookup_role_look"),
            (
                "Read the costume and preset for an exact role on a scoped plot; returns scan ref.",
                "Look up a role, not a performer's combined costumes, in the given scene plot.",
            ),
            (Parameter(("plot", "plot_ref")), Parameter(("role", "character"))),
        ),
        Tool(
            "rack",
            ("read_preset_scan", "inspect_rack_observation"),
            (
                "Read the actual rack look and slot observed for a plot's scan reference.",
                "Get the independent dresser scan rather than the planned preset.",
            ),
            (Parameter(("scan", "scan_ref")),),
        ),
        Tool(
            "cue",
            ("read_scene_standby", "lookup_wardrobe_cue"),
            (
                "Read the standby call and wing for an exact performance cue.",
                "Get the stage-side instruction attached to a scene cue reference.",
            ),
            (Parameter(("cue", "cue_ref")),),
        ),
    ),
    tasks=(
        Task(
            "cast",
            (
                (
                    User(
                        (
                            "Read cast entry {casting} for {actor}, {show} scene {scene}: which roles this scene, and what is the full double?",
                            "Which of {actor}'s roles appear in {show} scene {scene} per {casting}? Include both roles in the doubling.",
                            "For {show} scene {scene}, look at cast ref {casting}. Give me {actor}'s scene roles versus all their roles.",
                        )
                    ),
                    Call("cast", save_as="cast", casting="{casting}"),
                    Assistant(
                        (
                            "{cast.actor} in {cast.show}, scene {cast.scene}: {cast.roles}. Full doubling: {cast.doubling}.",
                        )
                    ),
                ),
            ),
            _cases("cast"),
        ),
        Task(
            "cue",
            (
                (
                    User(
                        (
                            "What standby call and side does {cue} list for {actor} in {show} scene {scene}?",
                            "Look up wardrobe cue {cue} for {show} scene {scene} on {actor}'s card. I need the call and wing, not the costume.",
                            "Read {cue}: what's the call and side for {actor}'s change in {show} scene {scene}?",
                        )
                    ),
                    Call("cue", cue="{cue}"),
                    Assistant(
                        (
                            "{result.show}, scene {result.scene}: {result.side}, {result.call}.",
                        )
                    ),
                ),
            ),
            _cases("cue"),
        ),
        Task(
            "exact_plot",
            (
                (
                    User(
                        (
                            "For {actor} as {role} in {show} scene {scene}, read the costume and preset on plot {plot_ref}.",
                            "Plot {plot_ref}, {show} scene {scene}: {actor} is {role} here. Which look and slot are planned?",
                            "Read the role {role} on {plot_ref} for {show} scene {scene}; I don't want {actor}'s other look.",
                        )
                    ),
                    Call("plot", save_as="look", plot="{plot_ref}", role="{role}"),
                    Assistant((_LOOK,)),
                ),
            ),
            _cases("plot"),
        ),
        Task(
            "audit_preset",
            (
                (
                    User(
                        (
                            "Check the rack against card {sheet} for {actor} as {role} in {show} scene {scene}; no changes.",
                            "At {sheet}, is the observed preset right for {role}, played by {actor} in {show} scene {scene}?",
                            "Compare {role}'s planned slot with its scan, using {sheet} for {show} scene {scene} and {actor}.",
                        )
                    ),
                    _CONTEXT,
                    _EXACT,
                    Call("rack", scan="{look.scan}"),
                    Assistant(
                        (_LOOK + " Scan: {result.look} at {result.slot}; it {match}.",)
                    ),
                ),
            ),
            _cases("audit"),
        ),
        Task(
            "unique_scene_role",
            (
                (
                    _BY_ACTOR,
                    _CONTEXT,
                    _CAST_READ,
                    Call(
                        "plot", save_as="look", plot="{ticket.plot}", role="{cast.role}"
                    ),
                    Assistant(
                        (
                            "{cast.roles} is {cast.actor}'s only role in this scene. "
                            + _LOOK,
                        )
                    ),
                ),
            ),
            _cases("unique"),
        ),
        Task(
            "ask_which_role",
            ((_BY_ACTOR, _CONTEXT, _CAST_READ, Assistant((_ASK,))),),
            _cases("ambiguous"),
        ),
        Task(
            "clarified_role",
            (
                (
                    _BY_ACTOR,
                    _CONTEXT,
                    _CAST_READ,
                    Assistant((_ASK,)),
                    User(
                        (
                            "I mean {role}.",
                            "The {role} look, please.",
                            "Use {role}, not the other character.",
                        )
                    ),
                    _EXACT,
                    Assistant((_LOOK,)),
                ),
            ),
            _cases("ambiguous"),
        ),
    ),
)

SIMULATIONS = {
    "ticket": (direct_case, _ticket),
    "cast": (direct_case, _cast),
    "plot": (direct_case, _plot),
    "rack": (direct_case, _rack),
    "cue": (direct_case, _cue),
}
