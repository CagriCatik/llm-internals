"""
dataset.py — Labeled Q&A dataset for supervised fine-tuning (SFT).

Format: each example is a (question, answer) pair.
The template uses only characters present in the Tiny Shakespeare vocabulary
(A-Z, a-z, space, newline, and the punctuation: ! $ & ' , - . : ; ?)
so the pretrained tokeniser handles every character without an unknown-token issue.

Template:
    QUESTION: <question text>
    ANSWER: <answer text>

The two fields are separated by a newline; examples are separated by two newlines.
"""

# ---------------------------------------------------------------------------
# Labeled examples
# ---------------------------------------------------------------------------
# Answers are written in Shakespeare's style so the pretrained model can
# generate them fluently — it has seen this kind of prose during pretraining.

EXAMPLES = [
    {
        "question": "Who is Hamlet?",
        "answer":
            "Hamlet is Prince of Denmark, a noble soul tormented by grief and doubt. "
            "His father was slain by his uncle Claudius, who now wears the crown and "
            "shares his mother's bed. Hamlet is learned, melancholy, and slow to act, "
            "yet when action comes it brings ruin to all he loves.",
    },
    {
        "question": "What is the nature of love?",
        "answer":
            "Love is a madness most discreet, a choking gall and a preserving sweet. "
            "It makes the wise man foolish and the coward bold. It is not love which "
            "alters when it alteration finds, nor bends with the remover to remove. "
            "Love is an ever-fixed mark that looks on tempests and is never shaken.",
    },
    {
        "question": "Who is Juliet?",
        "answer":
            "Juliet is daughter to old Capulet of Verona, scarce fourteen years of age "
            "yet rich in wisdom beyond her years. She loves Romeo of the rival house "
            "of Montague, and that love, born of a summer night, ends in the cold of "
            "the tomb. She dies not by another's hand but by her own, beside her Romeo.",
    },
    {
        "question": "What is honour?",
        "answer":
            "Honour is a word, and a word is air. Can honour set a leg? No. "
            "Or an arm? No. Or take away the grief of a wound? No. "
            "Honour hath no skill in surgery then. What is honour? A trim reckoning. "
            "Who hath it? He that died on Wednesday. Doth he feel it? No. "
            "It is insensible then. Yea, to the dead.",
    },
    {
        "question": "Who is Macbeth?",
        "answer":
            "Macbeth is a valiant Scottish general whose ambition outgrows his virtue. "
            "Spurred by the prophecy of three witches and the cold will of his lady, "
            "he murders good King Duncan in the darkness and seizes the throne. "
            "Guilt drives him to further blood until at last he falls by the sword "
            "of Macduff, who was not of woman born in the common sense.",
    },
    {
        "question": "What is jealousy?",
        "answer":
            "Jealousy is the green-eyed monster which doth mock the meat it feeds on. "
            "The poor fool that feels it grows suspicious of all kindness shown to "
            "those it loves. It needs no proof, only suspicion, and suspicion once "
            "planted in a noble mind can topple kingdoms and end in ruin and blood.",
    },
    {
        "question": "Who is Iago?",
        "answer":
            "Iago is ancient to the Moor Othello, passed over for promotion in favour "
            "of Cassio. He wraps himself in honesty whilst plotting the destruction "
            "of all who stand above him. He plants the seed of jealousy in Othello's "
            "mind with such art that the general himself becomes the instrument of "
            "Iago's revenge. I am not what I am, he says, and so it is.",
    },
    {
        "question": "What is mercy?",
        "answer":
            "The quality of mercy is not strained. It droppeth as the gentle rain "
            "from heaven upon the place beneath. It is twice blest: it blesseth him "
            "that gives and him that takes. It is mightiest in the mightiest, and "
            "it becomes the throned monarch better than his crown. It is an attribute "
            "of God himself, and earthly power doth then show likest God's when mercy "
            "seasons justice.",
    },
    {
        "question": "Who is Prospero?",
        "answer":
            "Prospero is the rightful Duke of Milan, usurped by his brother Antonio "
            "and cast adrift with his daughter Miranda. Long years on a deserted isle "
            "he has mastered the art of magic and commands the spirit Ariel and the "
            "monster Caliban. When fortune brings his enemies to his shores he works "
            "a tempest and sets all to rights, then breaks his staff and drowns his "
            "book, returning to the world of men.",
    },
    {
        "question": "What is ambition?",
        "answer":
            "Ambition is a grievous fault and grievously doth those who carry it "
            "answer for it in the end. It is the spur that pricks the sides of intent "
            "when no other virtues ride. Vaulting ambition overleaps itself and falls "
            "on the other side. Yet without ambition no great deed is done. "
            "The danger is not in wanting greatness but in seeking it by crooked means.",
    },
    {
        "question": "Who is King Lear?",
        "answer":
            "King Lear is an aged monarch of Britain who divides his kingdom between "
            "his three daughters according to their professed love for him. Two daughters "
            "flatter and betray him; only Cordelia loves him truly but speaks plainly "
            "and is disinherited. Stripped of power, exposed to storm and madness, "
            "he comes at last to wisdom when it is too late to save those he loves.",
    },
    {
        "question": "What is death?",
        "answer":
            "Death is the undiscovered country from whose bourn no traveller returns. "
            "It is the sleep that ends the heartache and the thousand natural shocks "
            "that flesh is heir to. Men fear it not for what it is but for what lies "
            "beyond it, for in that sleep of death what dreams may come must give us "
            "pause. It is the great equaliser: king and beggar share the same cold earth.",
    },
    {
        "question": "Who is Portia?",
        "answer":
            "Portia is a wealthy lady of Belmont, wise and witty beyond all suitors "
            "that seek her hand. Her father's will binds her to the man who chooses "
            "rightly among three caskets of gold, silver, and lead. Bassanio, choosing "
            "lead, wins her heart. She then disguises herself as a young lawyer and "
            "saves Antonio from the bond of Shylock, besting the merchant with his "
            "own law.",
    },
    {
        "question": "What is friendship?",
        "answer":
            "A friend is one who knows you as you are, understands where you have been, "
            "accepts what you have become, and still gently allows you to grow. "
            "True friendship is not the friend that speaks fair words in sunshine "
            "but he who stands beside you when the storm breaks and the false friends "
            "have stolen away into the night.",
    },
    {
        "question": "Who is Falstaff?",
        "answer":
            "Falstaff is a fat, witty, and shameless knight who is companion to young "
            "Prince Hal. He is a coward who boasts of valour, a thief who speaks of "
            "honour with contempt, and a liar of such invention that he almost "
            "convinces himself. Yet he is merry, and his company makes the tavern "
            "bright. When Hal becomes king he is cast off, and that rejection breaks "
            "something in the old knight.",
    },
    {
        "question": "What is time?",
        "answer":
            "Time is a great thief that steals away all that we love. Yet it is also "
            "a healer, for grief that seems unbearable in the morning grows lighter "
            "by evening. We say we will kill time, but time kills us. "
            "It moves at its own pace: too slow for those who wait, too swift for "
            "those who fear, and indifferent to all. In the end, time is the author "
            "of every story.",
    },
    {
        "question": "Who is Oberon?",
        "answer":
            "Oberon is King of the Fairies, proud and jealous, whose quarrel with "
            "his Queen Titania over a changeling boy sets the enchanted wood of Athens "
            "in disorder. He bids his servant Puck fetch the flower love-in-idleness, "
            "whose juice laid on sleeping eyes makes the waker dote on the first "
            "creature seen. Through his mischief four Athenian lovers are confused, "
            "then set aright, and Titania herself dotes on a weaver with an ass's head.",
    },
    {
        "question": "What is power?",
        "answer":
            "Power is a golden crown that weighs upon the head that wears it. "
            "It draws flatterers and drives away honest counsel. Those who seek it "
            "most desperately are often least fit to hold it, and those most fit "
            "are often least inclined to seek it. Power corrupts the soul quietly, "
            "so that those corrupted seldom know it until ruin stands at their door.",
    },
    {
        "question": "Who is Viola?",
        "answer":
            "Viola is a shipwrecked young woman who, stranded in Illyria, disguises "
            "herself as a boy named Cesario and enters the service of Duke Orsino. "
            "She falls in love with the Duke yet faithfully courts the lady Olivia "
            "on his behalf. Olivia, not knowing Cesario is a woman, falls in love "
            "with her. All is resolved when Viola's twin brother Sebastian arrives "
            "and the disguise is revealed.",
    },
    {
        "question": "What is grief?",
        "answer":
            "Grief is the price we pay for love, and so it is no small price. "
            "It comes as a wave: sometimes still, sometimes crashing. It makes the "
            "world strange, turns music to noise and food to ash. Yet grief also "
            "teaches us what we valued most in those we have lost, and in that "
            "teaching is a kind of gift that costs more than we wished to pay.",
    },
]

# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------
QUESTION_PREFIX = "QUESTION: "
ANSWER_PREFIX   = "ANSWER: "
SEPARATOR       = "\n\n"  # between examples


def format_example(question: str, answer: str) -> str:
    """Format a single Q&A pair into the training template."""
    return f"{QUESTION_PREFIX}{question}\n{ANSWER_PREFIX}{answer}"


def build_corpus() -> str:
    """Concatenate all examples into a single training string."""
    return SEPARATOR.join(
        format_example(ex["question"], ex["answer"]) for ex in EXAMPLES
    )


def question_prefix_len(question: str) -> int:
    """Number of characters in the question + answer-prefix portion.

    Used by sft.py to build the loss mask: everything up to and including
    'ANSWER: ' is masked out (loss = 0); only answer tokens are trained on.
    """
    return len(f"{QUESTION_PREFIX}{question}\n{ANSWER_PREFIX}")


if __name__ == "__main__":
    corpus = build_corpus()
    print(f"Dataset: {len(EXAMPLES)} examples, {len(corpus):,} characters")
    print("-" * 60)
    print(corpus[:500])
    print("...")
