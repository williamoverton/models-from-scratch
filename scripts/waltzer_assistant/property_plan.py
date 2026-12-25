"""Test a wider variety of changing properties without increasing the number of requests.

uv run --locked python scripts/waltzer_assistant/property_plan.py "$lab"
Reuses the 6,400 unaffected neighbour batches verbatim, not its 1,600 contrast batches.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random

from lesson_plan import Plan, encode
from model_tokenizer import Tokenizer
from neighbour_lessons import _REFUSALS, _record_code
from priority_plan import _replay
from word_boundaries import spaced_row

# Each subject has several countable attributes; dates and groups cut across subjects.
_SUBJECTS = {
    'choir': 'singers rehearsals concerts appearances auditions lessons practices recordings',
    'gallery': 'visitors volunteers paintings prints sales exhibits openings tours',
    'salon': 'appointments stylists cancellations customers bookings treatments calls reviews',
    'charity': 'donations donors volunteers campaigns events appeals applications grants',
    'newsletter': 'subscribers clicks views replies readers issues sponsors articles',
    'festival': 'visitors artists tickets films stages concerts workshops stalls',
    'magazine': 'subscribers editors writers advertisers stories interviews issues features',
    'restaurant': 'diners bookings cancellations orders chefs deliveries complaints reviews',
    'airline': 'departures arrivals passengers flights delays cancellations pilots routes',
    'theatre': 'performances visitors tickets actors bookings rehearsals shows auditions',
    'league': 'teams coaches matches players goals penalties referees games',
    'trail': 'hikers runners visitors guides signs bicycles races repairs',
    'conference': 'speakers tickets guests talks posters sessions workshops sponsors',
    'university': 'students courses applications admissions graduates lectures tutors exams',
    'clinic': 'visits nurses appointments calls referrals patients consultations cancellations',
    'cinema': 'bookings tickets screenings visitors films sales reviews viewers',
    'podcast': 'episodes listeners views guests comments downloads sponsors followers',
    'company': 'orders employees clients complaints meetings projects shipments contracts',
    'campus': 'courses applications classes students visitors teachers seminars groups',
    'bookshop': 'orders sales deliveries readers books returns reservations customers',
    'district': 'households homes schools offices businesses parks trees roads',
    'club': 'members guests events applications meetings sessions coaches matches',
    'course': 'lessons lectures exercises teachers assignments students submissions exams',
    'publisher': 'editors sales orders copies books writers authors titles',
}
_GROUPS = (
    ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'),
    ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
     'November', 'December'),
    ('spring', 'summer', 'autumn', 'winter'),
    ('2019', '2020', '2021', '2022', '2023', '2024', '2025'),
    ('last week', 'this week', 'last month', 'this month', 'last year', 'this year'),
    ('the morning', 'the afternoon', 'the evening'),
)
_HANDLES = ('cloud', 'pebble', 'bell', 'ember', 'prism', 'coast', 'ruby', 'circle',
            'cedar', 'brush', 'storm', 'plum', 'coral', 'spring', 'hill', 'lime')
_REQUESTS = (
    'For {entity} {code}, how many {what} were recorded{when}? Return only the count.',
    'I need the {what} total{when} for {entity} {code} from our files. Answer with just a number.',
    'In our records for {entity} {code}, find the number of {what}{when}. Give only the total.',
    'Our {entity} has code {code}. Look up {what}{when} and reply with the count alone.',
    'Report the number of {what} for {entity} {code}{when}. No other text.',
)
_DESCRIPTIONS = (
    'Find the total {what}{when} for a given {entity}.',
    'For the specified {entity}, return the count of {what}{when}.',
    'Reports how many {what} the {entity} recorded{when}.',
    'Look up a single {entity} by code and count its {what}{when}.',
)


def _group(index, rng):
    """Give two opposite property matches and one paired edit, three calls and three refusals."""
    entity, *others = rng.sample(list(_SUBJECTS), rng.randint(2, 4))
    terms = _SUBJECTS[entity].split()
    group = rng.choice(_GROUPS)
    periods = rng.sample(group, 2)
    if index % 3 == 0:
        attribute = rng.choice(terms)
        fields = [(attribute, period) for period in periods]
    elif index % 3 == 1:
        fields = [(what, periods[0]) for what in rng.sample(terms, 2)]
    else:
        fields = [(what, '') for what in rng.sample(terms, 2)]

    def labels(subject, field):
        """Give the field an explicit scope so each side of the contrast has one meaning."""
        what, when = field
        return {'entity': subject, 'what': what, 'when': f' during {when}' if when else ''}

    order = rng.sample([entity, *others], len(others) + 1)
    names = dict(zip(order, rng.sample(_HANDLES, len(order)), strict=True))
    style = rng.choice(_DESCRIPTIONS)

    def operation(subject, field):
        """The handle varies between examples but carries no information about the property."""
        return {'name': 'fetch_' + names[subject], 'parameters': [subject],
                'description': style.format(**labels(subject, field))}

    distractors = {s: operation(s, (rng.choice(_SUBJECTS[s].split()), rng.choice(periods) if index % 3 != 2 else ''))
                   for s in others}
    menus = [[operation(s, field) if s == entity else distractors[s] for s in order] for field in fields]
    handle = menus[0][order.index(entity)]['name']
    cases = []
    # In the first four rows neither an individual question nor an individual menu predicts the decision.
    code = _record_code(50000 + 2 * index)
    phrase = rng.choice(_REQUESTS)
    for slot in range(3):
        if slot == 2:
            code = _record_code(50001 + 2 * index)
            phrase = rng.choice(_REQUESTS)
        target = slot if slot < 2 else rng.randrange(2)
        request = phrase.format(**labels(entity, fields[target]), code=code)
        user = {'role': 'user', 'content': request}
        number = str(rng.randrange(1, 1000))
        call = {'name': handle, 'arguments': [code]}
        meta = {'schema_id': entity, 'task_id': str(index)}
        cases.append({'tools': menus[target], 'execution': meta, 'messages': [
            user, {'role': 'assistant', 'tool_call': call}, {'role': 'tool', 'content': number},
            {'role': 'assistant', 'content': number}]})
        cases.append({'tools': menus[1 - target], 'execution': meta, 'messages': [
            user, {'role': 'assistant', 'content': rng.choice(_REFUSALS)}]})
    return cases


def prepare(lab):
    """Keep parent, duration, batch placement and all non-intervention examples comparable."""
    rng = Random(85177)
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    baseline = json.loads((lab / 'neighbour-words.json').read_bytes())
    index = 0
    stats = Counter()
    with ExitStack() as stack:
        plan = Plan(lab, 'properties-words', stack)
        for family, rows in _replay(lab, 'neighbour-words', set(baseline['counts'])):
            if family != 'contrast':
                plan.add(family, rows)
                continue
            batch = _group(index, rng)
            rng.shuffle(batch)
            packed = [spaced_row(tokenizer, family, encode(tokenizer, r), stats) for r in batch]
            plan.add(family, packed, shared=False)
            index += 1
        if plan.shared.hexdigest() != baseline['shared'] or index != 1600:
            raise ValueError('Different non-contrast replay or count')
        plan.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
