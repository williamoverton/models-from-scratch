"""Distinguish omitted orientation from commentary changes in an exact translated pair."""

from functools import partial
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


_DIRECTIONS = (
    (
        "Find the notch above the label.",
        "Busca la muesca encima de la etiqueta.",
        "Repérez l'encoche au-dessus du cartel.",
    ),
    (
        "Start at the lowest rail.",
        "Empieza por el travesaño inferior.",
        "Commencez par la traverse du bas.",
    ),
    (
        "Face the panel beside the door.",
        "Mira el panel junto a la puerta.",
        "Placez-vous face au panneau près de la porte.",
    ),
    (
        "Look to the left of the plinth.",
        "Mira a la izquierda del pedestal.",
        "Regardez à gauche du socle.",
    ),
    (
        "Locate the seam at shoulder height.",
        "Localiza la unión a la altura del hombro.",
        "Repérez le joint à hauteur d'épaule.",
    ),
    (
        "Find the recess below the handle.",
        "Busca el hueco debajo del asa.",
        "Repérez le creux sous la poignée.",
    ),
    (
        "Begin by the right-hand rail.",
        "Empieza junto al pasamanos derecho.",
        "Commencez près de la rampe de droite.",
    ),
    (
        "Move toward the corner by the window.",
        "Acércate a la esquina junto a la ventana.",
        "Avancez vers le coin près de la fenêtre.",
    ),
    (
        "Find the lighter tile nearest the exit.",
        "Busca la baldosa clara más cercana a la salida.",
        "Repérez le carreau clair le plus proche de la sortie.",
    ),
    (
        "Face the end with the curved rim.",
        "Colócate frente al extremo con el borde curvo.",
        "Placez-vous face à l'extrémité au bord courbe.",
    ),
    (
        "Start alongside the round support.",
        "Empieza junto al soporte redondo.",
        "Commencez près du support rond.",
    ),
    (
        "Look down to the base of the post.",
        "Mira hacia la base del poste.",
        "Regardez vers le pied du montant.",
    ),
)
_COMMENTARY = (
    (
        "The artist returned to this motif.",
        "El motivo aparece también en sus dibujos.",
        "Ce motif revient dans ses dessins.",
    ),
    (
        "The surface was worked by hand.",
        "La textura recuerda a la arcilla seca.",
        "La texture évoque l'argile sèche.",
    ),
    (
        "The piece was made in winter.",
        "El taller daba a un patio.",
        "L'atelier donnait sur une cour.",
    ),
    (
        "The finish was added in layers.",
        "Quedan huellas del pincel.",
        "Il reste des traces de pinceau.",
    ),
    (
        "It was shown here before.",
        "La obra viajó después a otra ciudad.",
        "L'œuvre a ensuite voyagé dans une autre ville.",
    ),
    (
        "The maker used reclaimed wood.",
        "La madera conserva marcas de uso.",
        "Le bois garde des marques d'usage.",
    ),
)


def _registry():
    rng = Random(71922)
    originals, maps, localizations, reports = {}, {}, {}, {}
    keys = iter(rng.sample(range(0x10000, 0x100000), 8 * 5 * 480))
    for state in (
        "omitted",
        "commentary_only",
        "wrong_pair",
        "draft",
        "no_source_orientation",
    ):
        for _ in range(480):
            (
                source,
                neighbor,
                mapping,
                target,
                orientation,
                other_unit,
                extra_unit,
                report,
            ) = (f"{next(keys):05x}" for _ in range(8))
            locale = rng.choice((1, 2))
            direction, adjacent_direction, extra_direction = rng.sample(_DIRECTIONS, 3)
            commentary = rng.choice(_COMMENTARY)
            originals[source] = {
                "pair_map": mapping,
                "orientation_unit": None
                if state == "no_source_orientation"
                else orientation,
                "orientation": None
                if state == "no_source_orientation"
                else direction[0],
                "commentary": commentary[0],
            }
            maps[mapping] = {
                "source": neighbor if state == "wrong_pair" else source,
                "locale": ("Spanish", "French")[locale - 1],
                "target": target,
            }
            units = (
                {orientation: direction[locale]} if state == "commentary_only" else {}
            )
            total_units = rng.randrange(1, 3)
            unrelated = (
                (other_unit, adjacent_direction[locale]),
                (extra_unit, extra_direction[locale]),
            )
            units.update(unrelated[: total_units - len(units)])
            localizations[target] = {
                "edition": "draft" if state == "draft" else "released",
                "spoken_orientation": units,
                "commentary": commentary[locale],
            }
            if state in ("omitted", "commentary_only"):
                reports[report] = {"source": source, "finding": "Orientation omitted"}
    return originals, maps, localizations, reports


_ORIGINALS, _MAPS, _LOCALIZATIONS, _REPORTS = _registry()
_SOURCE_BY_UNIT = {
    entry["orientation_unit"]: source
    for source, entry in _ORIGINALS.items()
    if entry["orientation_unit"] is not None
}


def _source(source):
    return _ORIGINALS[source]


def _pair(mapping):
    return _MAPS[mapping]


def _localized(target):
    return _LOCALIZATIONS[target]


def _report(report):
    return _REPORTS[report]


def _disposition(source):
    original = _ORIGINALS[source]
    if original["orientation_unit"] is None:
        return "no_source_orientation"
    pair = _MAPS[original["pair_map"]]
    if pair["source"] != source:
        return "wrong_pair"
    localized = _LOCALIZATIONS[pair["target"]]
    if localized["edition"] != "released":
        return "draft"
    return (
        "commentary_only"
        if original["orientation_unit"] in localized["spoken_orientation"]
        else "omitted"
    )


def _flag(target, unit):
    source = _SOURCE_BY_UNIT.get(unit)
    if source is not None and _disposition(source) == "omitted":
        pair = _MAPS[_ORIGINALS[source]["pair_map"]]
        if pair["target"] == target:
            return {"status": "flagged"}
    return {"status": "not flagged"}


def _cases(rng, count, *, state=None):
    pool = [
        source
        for source in _ORIGINALS
        if state is None or _disposition(source) == state
    ]
    for source in rng.sample(pool, count):
        mapping = _ORIGINALS[source]["pair_map"]
        yield {"source": source, "mapping": mapping, "target": _MAPS[mapping]["target"]}


def _report_cases(rng, count, *, holds):
    comparison = "omitted" if holds else "commentary_only"
    pool = [
        report
        for report, entry in _REPORTS.items()
        if _disposition(entry["source"]) == comparison
    ]
    return ({"report": report} for report in rng.sample(pool, count))


_REVIEW = User(
    (
        "Flag missing orientation in the linked released translation for {source}, but only for an exact segment match. Don't flag differences in commentary.",
        "Check {source} against its exact released translation. File an issue only if a source orientation cue is absent, not for changed interpretation.",
        "Review the linked translation of {source}. Record an omission only with an exact match and a released target missing the original orientation cue; leave commentary alone.",
    )
)
_VERIFY = User(
    (
        "Is the orientation-omission finding in report {report} still true of the exact released translation? Read the current pair.",
        "Verify {report} against the current narration and its matched released translation. Does the original orientation cue remain missing?",
        "Check whether {report}'s omission finding still holds. Compare orientation across the exact current pair, not the commentary.",
    )
)
_SOURCE = Call("source", source="{source}", save_as="original")
_PAIR = Call("pair", mapping="{original.pair_map}", save_as="pairing")
_LOCAL = Call("localized", target="{pairing.target}", save_as="localized")


def _review_task(state, tail, reply):
    return Task(
        state,
        ((_REVIEW, _SOURCE, *tail, Assistant((reply,))),),
        partial(_cases, state=state),
    )


def _verify_task(holds, reply):
    return Task(
        "still_omitted" if holds else "restored_orientation",
        (
            (
                _VERIFY,
                Call("report", report="{report}", save_as="archived"),
                Call("source", source="{archived.source}", save_as="original"),
                _PAIR,
                _LOCAL,
                Assistant((reply,)),
            ),
        ),
        partial(_report_cases, holds=holds),
    )


_MAPPING = Parameter(("mapping", "pair_map"))
_TARGET = Parameter(("target", "translated_segment"))
SCHEMA = Schema(
    id="exhibit_audio_description_translation_completeness",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_source_audio_segment", "get_original_narration_units"),
            (
                "Read original orientation unit, commentary and exact pair-map link.",
                "Get the source narration's orientation and commentary separately, with its correspondence reference.",
            ),
            (Parameter(("source", "original_segment")),),
        ),
        Tool(
            "pair",
            ("read_exact_segment_correspondence", "lookup_audio_translation_pair"),
            (
                "Read exact original and translated segment IDs and target language.",
                "Get the source-target pair and locale from its alignment map.",
            ),
            (_MAPPING,),
        ),
        Tool(
            "localized",
            ("read_translated_audio_segment", "get_spoken_localized_units"),
            (
                "Read delivered orientation by unit ID, commentary and release state.",
                "Get spoken unit IDs with localized wording, commentary, and draft or released status.",
            ),
            (_TARGET,),
        ),
        Tool(
            "flag",
            (
                "flag_missing_orientation_unit",
                "record_translation_orientation_omission",
            ),
            (
                "File an omission for one source orientation unit in a released translated segment.",
                "Report a missing orientation cue, keyed by translated segment and exact unit.",
            ),
            (_TARGET, Parameter(("unit", "orientation_unit"))),
        ),
        Tool(
            "report",
            ("read_translation_omission_report", "get_archived_orientation_finding"),
            (
                "Read the past omission finding and its linked source segment.",
                "Retrieve the historical orientation report, not current translation status.",
            ),
            (Parameter(("report", "omission_record")),),
        ),
    ),
    tasks=(
        Task(
            "source_units",
            (
                (
                    User(
                        (
                            "Which part of original segment {source} gives orientation, and which is commentary?",
                            "Separate the orientation from the interpretation in {source}; don't open an issue.",
                            "Show the original orientation and commentary for {source}, as recorded.",
                        )
                    ),
                    _SOURCE,
                    Assistant(
                        (
                            "Orientation: {original.orientation} Commentary: {original.commentary}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_only",
            (
                (
                    User(
                        (
                            "What exact segment correspondence is on alignment map {mapping}?",
                            "List the original, translated segment, and language in {mapping}.",
                            "Which two segments does correspondence record {mapping} actually link?",
                        )
                    ),
                    Call("pair", mapping="{mapping}"),
                    Assistant(
                        (
                            "Source {result.source} corresponds to {result.locale} segment {result.target}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "localized_only",
            (
                (
                    User(
                        (
                            "Read the spoken orientation units of translated segment {target} and its release state.",
                            "What orientation is recorded on translated segment {target}, and has it been released?",
                            "Pull the localized directions and edition status for {target}; don't compare or file anything.",
                        )
                    ),
                    Call("localized", target="{target}"),
                    Assistant(
                        (
                            "Edition: {result.edition}. Spoken orientation: {result.spoken_orientation}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _review_task(
            "omitted",
            (
                _PAIR,
                _LOCAL,
                Call(
                    "flag",
                    target="{pairing.target}",
                    unit="{original.orientation_unit}",
                ),
            ),
            "I filed an omission for '{original.orientation}' in {pairing.target}. I did not flag the commentary.",
        ),
        _review_task(
            "commentary_only",
            (_PAIR, _LOCAL),
            "The translation carries orientation unit {original.orientation_unit}. Different commentary isn't a missing direction; I didn't file a flag.",
        ),
        _review_task(
            "wrong_pair",
            (_PAIR,),
            "The map names source {pairing.source}, not {source}. I couldn't establish exact correspondence, so I did not file a flag.",
        ),
        _review_task(
            "draft",
            (_PAIR, _LOCAL),
            "The exact match {pairing.target} is a draft, not a released translation. I didn't file a flag.",
        ),
        _review_task(
            "no_source_orientation",
            (),
            "The original records commentary but no orientation cue to omit. No flag was filed.",
        ),
        _verify_task(
            True,
            "The report still holds. Orientation unit {original.orientation_unit} is absent from the matched released segment.",
        ),
        _verify_task(
            False,
            "The report no longer holds. The matched released segment now speaks orientation unit {original.orientation_unit}.",
        ),
    ),
)
SIMULATIONS = {
    "source": (direct_case, _source),
    "pair": (direct_case, _pair),
    "localized": (direct_case, _localized),
    "flag": (direct_case, _flag),
    "report": (direct_case, _report),
}
