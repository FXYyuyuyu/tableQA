"""DialogueState: the committed multi-turn state (predicted history — gold never enters).

Motivation is measured, not aesthetic: cascade coefficient 2.75x (P(wrong|prev wrong)=53% vs 19%),
so what we commit here IS the dominant error mechanism, and every commit is traced."""
from dataclasses import dataclass, field


@dataclass
class TurnCommit:
    turn_id: int
    utterance: str
    pred_sql: str
    carried_text: str          # what actually enters the next prompt (full CoE trace or bare SQL)
    sql_state: dict = None


@dataclass
class DialogueState:
    dialog_id: str = ''
    db_id: str = ''
    commits: list = field(default_factory=list)

    def commit(self, turn_id, utterance, pred_sql, carried_text, sql_state=None):
        self.commits.append(TurnCommit(turn_id, utterance, pred_sql, carried_text,
                                       sql_state.to_dict() if sql_state is not None else None))

    def interaction(self, current_utterance=None):
        """Legacy-format history for the prompt builder: [{'utterance','query'}...]."""
        out = [{'utterance': c.utterance, 'query': c.carried_text} for c in self.commits]
        if current_utterance is not None:
            out.append({'utterance': current_utterance})
        return out
