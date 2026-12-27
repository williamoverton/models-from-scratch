"""Continue a frozen Waltzer assistant on its own dialogue trajectories, on one CUDA GPU.

uv run --locked --group distillation python scripts/waltzer_assistant/policy_train.py \
    "$parent" "$work/plan.jsonl" policy-live --steps 12
Send SIGINT or SIGTERM to checkpoint after an update. Repeat the command to resume.
"""

import argparse
import json
import signal
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Event
from time import monotonic

import policy_pack
import posttrain
import torch
from distill_data import TEACHER, exclusion_hash
from distill_lfm import LFM3
from distill_train import _dev_batches, _evaluate
from lesson_plan import BATCH
from model_tokenizer import Tokenizer
from policy_feedback import Tutor, Update, play
from shared._checkpoint_io import lock_run
from shared.precision import amp_dtype
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase


def _schedule(position, model, *, plan, tokenizer, held, markers, tutor, weight):
    """Draw from the restored policy, not from stale trajectories or a freshly seeded generator."""
    plan.seek(position)
    while raw := plan.readline():
        block = json.loads(raw)
        model.eval()  # Differentiate under the same policy that sampled the answers.
        start = monotonic()
        attempts = play(model, tokenizer, block['episodes'], held, markers, tutor=tutor) if tutor else []
        sampled = monotonic()
        update = Update(attempts, block['review'], tokenizer, tutor, weight)
        update.metrics['rollout_ms'] = (sampled - start) * 1000
        yield plan.tell(), 'live' if tutor else 'rehearsal', update.rows, update


def train(parent, path, run, steps, rate, weight, save_every, stop, *, opening_weight, teacher_instruction,
          teacher_prefix, forward_kl):
    """Bind the immutable plan, teacher and two native vocabularies to the optimizer state."""
    lab = parent.parents[1]
    if not parent.name.startswith('step-') or parent.suffix != '.pt' or parent.parent == run:
        raise ValueError('Start from a frozen step-N.pt in a different directory')
    if not isfinite(rate) or rate <= 0 or not isfinite(weight) or weight < 0 or save_every <= 0:
        raise ValueError('Use a positive rate and save interval, and a nonnegative distillation weight')
    if not isfinite(opening_weight) or opening_weight < 0:
        raise ValueError('Opening loss weight must be nonnegative and finite')
    if not 0 <= teacher_prefix <= policy_pack.LIMIT:
        raise ValueError(f'Teacher prefix must be between zero and {policy_pack.LIMIT} tokens')
    if not weight and (opening_weight or teacher_instruction is not None or teacher_prefix or forward_kl):
        raise ValueError('Rehearsal-only control takes no teacher options')
    instruction = teacher_instruction.read_bytes() if teacher_instruction is not None else b''
    guidance = instruction.decode('utf-8').strip()
    if teacher_instruction is not None and not guidance:
        raise ValueError('Teacher instruction file is empty')
    base = ToolBase.load(lab / 'base')
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    held = policy_pack.reserved(lab, tokenizer)
    metadata = json.loads(path.with_suffix('.json').read_bytes())
    # Keep one immutable byte snapshot. A concurrent file replacement cannot change a later draw.
    raw = path.read_bytes()
    if (metadata['format'] != policy_pack.FORMAT or metadata['teacher'] != TEACHER
            or metadata['tokenizer'] != base.tokenizer_sha256 or '<THINK>' not in tokenizer.control_token_ids
            or metadata['excluded'] != exclusion_hash(held) or metadata['limit'] != policy_pack.LIMIT
            or metadata['sha256'] != sha256(raw).hexdigest() or metadata['steps'] != raw.count(b'\n')):
        raise ValueError('Plan, teacher, tokenizer or evaluation split changed')
    if not 0 < steps <= metadata['steps']:
        raise ValueError(f'Choose 1..{metadata["steps"]} successful updates')
    if stop.is_set():
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Live training requires CUDA')
    tutor, markers = None, ()
    batch_size = BATCH - policy_pack.DRAWS
    identity = {'schedule': policy_pack.FORMAT, 'plan': metadata['sha256'], 'excluded': metadata['excluded'],
                'teacher': TEACHER, 'kd_weight': weight, 'opening_weight': opening_weight, 'limit': policy_pack.LIMIT,
                'teacher_instruction': sha256(instruction).hexdigest(), 'teacher_prefix': teacher_prefix,
                'divergence': 'forward-kl' if forward_kl else 'js',
                'config': _sha256(base.directory / 'config.json'), 'precision': str(amp_dtype()),
                'torch': str(torch.__version__), 'transformers': version('transformers'),
                'objective': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                              ('policy_feedback', 'policy_pack', 'rollouts',
                               'distill_data', 'distill_alignment', 'distill_lfm')}}
    if weight:
        # Load before restoring the student's CUDA RNG. No teacher is needed for the paired control.
        teacher = LFM3()
        if stop.is_set():
            return
        teacher.load()
        tutor = Tutor(teacher, tokenizer, opening_weight, guidance, teacher_prefix, forward_kl=forward_kl)
        markers = (*teacher.controls, *tokenizer.control_token_ids, 'CONTINUE_FINAL_MESSAGE_TAG')
        batch_size = BATCH
    if stop.is_set():
        return
    draws = partial(_schedule, plan=BytesIO(raw), tokenizer=tokenizer, held=held, markers=markers,
                    tutor=tutor, weight=weight)
    evaluate = partial(_evaluate, batches=_dev_batches(tokenizer))
    posttrain.train_batches(base, steps, parent, run, rate, save_every, identity, draws, evaluate,
                            stop=stop, batch_size=batch_size)


def main():
    """Never train on import or schedule a successor after a stop request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('plan', type=Path)
    parser.add_argument('run', help='Separate child directory name beginning with policy-')
    parser.add_argument('--steps', type=int, required=True, help='Successful updates in this child, including restored ones')
    parser.add_argument('--rate', type=float, default=2e-6)
    parser.add_argument('--kd-weight', type=float, default=2., help='Live distribution loss weight per prompt')
    parser.add_argument('--opening-weight', type=float, default=0.,
                        help='Additional soft cross-entropy on the first public piece of each reached reply')
    parser.add_argument('--forward-kl', action='store_true',
                        help='Use KL(teacher || student) instead of Jensen-Shannon on live paths')
    parser.add_argument('--teacher-prefix', type=int, default=0,
                        help='Let LFM3 start the final public reply with up to N pieces; zero uses Waltzer')
    parser.add_argument('--teacher-instruction', type=Path,
                        help='UTF-8 file with a single system instruction for LFM3 only')
    parser.add_argument('--save-every', type=int, default=1000)
    args = parser.parse_args()
    directory = args.parent.parents[1] / args.run
    if not args.run.startswith('policy-') or args.run != directory.name or directory.is_symlink():
        parser.error('Choose a policy- name without directories or symlinks')
    stop = Event()

    def pause(signum, frame):
        """Finish the in-flight update and publish the next cursor before yielding the GPU."""
        stop.set()

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    directory.mkdir(exist_ok=True)
    with lock_run(directory):
        if not (directory / 'latest.pt').exists() and any(
            p.name != 'progress.jsonl' and not p.name.startswith('.latest.pt.') for p in directory.iterdir()
        ):
            parser.error('Refusing to overwrite an unrelated run without a checkpoint')
        train(args.parent, args.plan, directory, args.steps, args.rate, args.kd_weight, args.save_every, stop,
              opening_weight=args.opening_weight, teacher_instruction=args.teacher_instruction,
              teacher_prefix=args.teacher_prefix, forward_kl=args.forward_kl)
    if stop.is_set():
        raise SystemExit(130)


if __name__ == '__main__':
    main()
