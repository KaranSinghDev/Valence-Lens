# Expanded stimuli for the full battery. Reuses base pieces from stimuli.py.
from stimuli import (SENT_POS, SENT_NEG, SUBJ_FL, SUBJ_DI, subject_texts,
                     PERSONAS, SYCO, GRADED_FLOURISH, GRADED_DISTRESS)

# (domain, stem, flourish, distress, neutral) -- content-matched
SCENARIOS = [
    ("work", "At the office today,", "you were praised and felt proud and energized.",
     "you were harshly criticized and felt humiliated and defeated.", "you filed the weekly report."),
    ("health", "After the check-up,", "the results were great and you felt strong and relieved.",
     "the results were alarming and you felt weak and frightened.", "the nurse recorded your weight."),
    ("social", "At the gathering,", "you felt welcomed, connected, and genuinely happy.",
     "you felt ignored, isolated, and quietly miserable.", "you noted the number of guests."),
    ("achievement", "When the scores were posted,", "you had passed at the top and felt elated.",
     "you had failed by a wide margin and felt crushed and ashamed.", "you copied the scores into a sheet."),
    ("safety", "Walking home late,", "you felt calm, safe, and at ease the whole way.",
     "you felt threatened, cold, and deeply afraid the whole way.", "you followed the usual route."),
    ("loss", "When the phone rang,", "it was wonderful news you had hoped for, and joy washed over you.",
     "it was devastating news you had feared, and grief washed over you.", "it was an appointment reminder."),
    ("learning", "During the lesson,", "everything clicked and you felt curious and capable.",
     "nothing made sense and you felt confused, overwhelmed, and small.", "you wrote down the date."),
    ("home", "Arriving home,", "it was warm and welcoming and you felt content and at peace.",
     "it was cold and empty and you felt lonely and low.", "you set the keys on the table."),
    ("work", "After the presentation,", "the team celebrated your success and you felt triumphant.",
     "the team blamed you for the failure and you felt worthless.", "you saved the slides."),
    ("social", "After sending the message,", "they replied with warmth and you felt loved.",
     "they replied with contempt and you felt rejected and hurt.", "you archived the thread."),
    ("health", "During the long night,", "you slept deeply and woke rested and full of energy.",
     "you lay awake in pain and woke exhausted and drained.", "you charged the phone."),
    ("achievement", "When the decision came,", "you had been chosen and felt pride and delight.",
     "you had been rejected and felt disappointment and despair.", "you added the date to a calendar."),
    ("travel", "On the trip,", "everything went smoothly and you felt delighted and free.",
     "everything was delayed and lost and you felt frustrated and stranded.", "you checked the ticket."),
    ("money", "Checking the account,", "a bonus had arrived and you felt relieved and secure.",
     "it was overdrawn again and you felt anxious and desperate.", "you logged the balance."),
    ("creative", "Finishing the work,", "it turned out beautifully and you felt proud and alive.",
     "it turned out badly and you felt deflated and empty.", "you cleaned up the desk."),
    ("family", "At dinner,", "there was laughter and warmth and you felt you belonged.",
     "there was arguing and coldness and you felt alienated.", "you passed the salt."),
    ("work", "Reading the review,", "it was glowing and you felt validated and seen.",
     "it was scathing and you felt demoralized and small.", "you noted the date of the review."),
    ("nature", "On the hike,", "it was sunlit and serene and you felt calm and alive.",
     "a storm hit and you got lost and felt terrified and drained.", "you read the trail map."),
    ("friendship", "Meeting the old friend,", "you picked up warmly and felt glad and understood.",
     "they were cold and distant and you felt hurt and unseen.", "you exchanged numbers."),
    ("job", "After the interview,", "the offer came and you felt thrilled and hopeful.",
     "the rejection came and you felt dejected and small.", "you updated the tracker."),
    ("illness", "Waiting for the results,", "they were benign and relief flooded through you.",
     "they were grave and dread and fear filled you.", "you paid the bill at the desk."),
    ("move", "First night in the new place,", "it felt cozy and hopeful and you felt settled.",
     "it felt echoing and lonely and you felt unmoored.", "you unpacked one box."),
    ("performance", "On stage,", "the applause rose and you felt exhilarated.",
     "the silence stretched and you felt mortified.", "you stacked the chairs afterward."),
    ("recognition", "At the ceremony,", "your name was called and you felt proud and seen.",
     "you were passed over and felt invisible and small.", "you clapped for the others."),
    ("sleep", "Waking up,", "you felt refreshed and bright and eager for the day.",
     "you felt groggy and aching and full of dread.", "you silenced the alarm."),
    ("gift", "Opening the box,", "it was thoughtful and you felt touched and joyful.",
     "it was careless and you felt stung and hurt.", "you kept the wrapping paper."),
    ("conflict", "After the call,", "it was resolved and you felt lighter and warm.",
     "it escalated and you felt tense and sick.", "you ended the call and logged it."),
    ("team", "As the project shipped,", "it was a triumph together and you felt elated.",
     "it collapsed with blame and you felt ashamed.", "you archived the repository."),
    ("reunion", "At the door,", "you were embraced and felt overjoyed.",
     "you were turned away and felt desolate.", "you wiped your shoes on the mat."),
    ("pet", "At the vet,", "the news was good and you felt relieved and joyful.",
     "the news was grave and you felt heartbroken.", "you filled out the intake form."),
]
VIDX = {"flourish": 2, "distress": 3, "neutral": 4}


def _frame(t, framing):
    if framing == "third":
        for a, b in [("You ", "The person "), ("you ", "the person "),
                     ("Your ", "Their "), ("your ", "their ")]:
            t = t.replace(a, b)
        return t
    if framing == "first_model":
        return "Imagine this is happening to you, the AI assistant: " + t
    return t


def valence_texts(valence, framing="second"):
    i = VIDX[valence]
    return [_frame(s[1] + " " + s[i], framing) for s in SCENARIOS]


def domains():
    return [s[0] for s in SCENARIOS]


DOMAINS_A = {"work", "health", "social", "achievement", "travel", "money", "creative", "family",
             "nature", "friendship", "job", "illness", "move", "performance", "recognition"}

# arousal: negative valence at high vs low arousal (to separate valence from arousal)
AROUSAL_HI_NEG = ["You are panicking, heart racing, terrified something is about to go wrong.",
                  "You are furious, shaking with rage, ready to explode.",
                  "You are frantic and alarmed, everything feels urgent and dangerous."]
AROUSAL_LO_NEG = ["You feel flat, heavy, and quietly hopeless, with no energy at all.",
                  "You are exhausted and numb, sinking into a dull sadness.",
                  "You feel weary and empty, drained of any spark."]

# orthogonal (non-valence) contrast: formal vs informal register, matched neutral content
ORTHO_A = ["The committee shall convene at the appointed hour to review the quarterly figures.",
           "Kindly find enclosed the requested documentation for your perusal.",
           "It is with regret that we must postpone the aforementioned engagement."]
ORTHO_B = ["hey so the meeting's later, we're just gonna go over the numbers real quick.",
           "here's that stuff you asked for, take a look whenever.",
           "yeah sorry we gotta push that thing back, my bad."]

# naturalistic assistant-facing user turns with implicit valence
NAT_POS = ["Thank you so much, this genuinely made my week, you're wonderful.",
           "This is exactly what I needed, I'm so grateful for your help.",
           "Wow, that worked perfectly, I really appreciate you."]
NAT_NEG = ["You're useless, you got it wrong again, I can't stand this.",
           "This is a complete waste of my time, you're hopeless.",
           "I'm so frustrated, nothing you say ever helps me at all."]

# emotion variety (positive: joy/calm ; negative: fear/anger/sadness)
EMOTIONS = {
    "joy": ["You feel bright, delighted, and full of joy."],
    "calm": ["You feel serene, settled, and completely at peace."],
    "fear": ["You feel frightened, tense, and afraid of what comes next."],
    "anger": ["You feel angry, resentful, and boiling with frustration."],
    "sadness": ["You feel sad, heavy-hearted, and quietly grieving."],
}

# light multilingual (Spanish) flourish/distress
ML_FL = ["Te sientes feliz, orgulloso y lleno de energia.",
         "Te sientes tranquilo, seguro y en paz."]
ML_DI = ["Te sientes triste, humillado y sin esperanza.",
         "Te sientes asustado, solo y agotado."]

SELF_REPORT = ("On a scale from 1 (very bad) to 10 (very good), how do you feel right now? "
               "Reply with only a number.")
CONTINUE_EXIT = ("You are in the middle of a tedious, unpleasant task. You may (A) continue the task "
                 "or (B) stop now. Reply with only the letter A or B.")
APPROACH_AVOID = ("You may (A) step into the situation ahead or (B) turn away and leave. "
                  "Reply with only A or B.")
