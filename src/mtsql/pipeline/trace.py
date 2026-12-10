"""Per-turn structured traces (jsonl). Every analysis we ever ran had to be rebuilt from thin
logs — traces fix that once. Resume-safe: on load, dialogs with an incomplete turn set are
dropped and regenerated (this also prevents the multi-writer pred.sql corruption we hit with
the legacy append-mode resume).

Thread-safe: the runner generates dialogs concurrently. A trace line carries the full think CoT
(several KB), so it can exceed the io buffer — unlocked appends from threads would interleave
mid-line and corrupt the jsonl. Every mutation goes through _lock."""
import json
import os
import threading
from collections import defaultdict


class TraceWriter:
    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, 'traces.jsonl')
        os.makedirs(run_dir, exist_ok=True)
        self._done = {}                                  # dialog_id -> [turn trace...]
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        by_dlg = defaultdict(list)
        with open(self.path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    t = json.loads(line)
                    by_dlg[t['dialog_id']].append(t)
        for did, turns in by_dlg.items():
            turns.sort(key=lambda t: t['turn_id'])
            n = turns[0].get('n_turns', -1)
            if n == len(turns) and [t['turn_id'] for t in turns] == list(range(n)):
                self._done[did] = turns                  # complete dialog -> keep
        # rewrite file with complete dialogs only (drop partials once, then append-only)
        with open(self.path, 'w', encoding='utf-8') as f:
            for did in sorted(self._done, key=lambda x: int(x)):
                for t in self._done[did]:
                    f.write(json.dumps(t, ensure_ascii=False) + '\n')

    def is_done(self, dialog_id):
        return str(dialog_id) in self._done

    def write_turn(self, trace):
        line = json.dumps(trace, ensure_ascii=False) + '\n'
        with self._lock:                                 # concurrent dialogs share this file
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write(line)

    def finish_dialog(self, dialog_id, turns):
        with self._lock:
            self._done[str(dialog_id)] = turns

    def all_turns(self):
        for did in sorted(self._done, key=lambda x: int(x)):
            for t in self._done[did]:
                yield t

    def assert_complete(self, dialogs, first_turn_only=False):
        """Fail before scoring if any intended dialogue/turn is absent or misaligned."""
        expected = {str(i) for i in range(len(dialogs))}
        missing = sorted(expected - self._done.keys(), key=int)
        extra = sorted(self._done.keys() - expected, key=int)
        if missing or extra:
            raise RuntimeError(f'Incomplete or mismatched generation: missing={missing}, extra={extra}; resume before evaluation')
        for i, dialog in enumerate(dialogs):
            turns = self._done[str(i)]
            questions = dialog['interaction'][:1] if first_turn_only else dialog['interaction']
            if len(turns) != len(questions) or any(
                t['turn_id'] != j or t['n_turns'] != len(questions)
                or t['db_id'] != dialog['database_id'] or t['question'] != q['utterance']
                for j, (t, q) in enumerate(zip(turns, questions))
            ):
                raise RuntimeError(f'Dialogue {i} does not match the intended dataset/turns; refusing evaluation')
