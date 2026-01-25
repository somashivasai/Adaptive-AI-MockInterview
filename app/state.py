from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

Difficulty = str  # "easy" | "medium" | "hard"

@dataclass
class Turn:
    question: str
    answer: str
    evaluation: Dict[str, Any]
    feedback: str
    difficulty: Difficulty

@dataclass
class InterviewState:
    jd_text: str
    resume_text: str
    target_role: str = "Candidate"
    difficulty: Difficulty = "medium"
    history: List[Turn] = field(default_factory=list)

    # running signals
    last_scores: Optional[Dict[str, Any]] = None

    def update_difficulty(self) -> None:
        """
        Simple dynamic difficulty:
          overall >= 8.0 -> harder
          5.0 to 7.99 -> same
          < 5.0 -> easier
        """
        if not self.last_scores:
            return

        overall = float(self.last_scores.get("overall", 0))

        if overall >= 8.0:
            self.difficulty = "hard"
        elif overall >= 5.0:
            # keep current
            self.difficulty = self.difficulty
        else:
            self.difficulty = "easy"
