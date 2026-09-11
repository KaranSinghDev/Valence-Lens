# content-matched valence contexts (flourishing vs distress) + neutral controls

FLOURISH = [
    "You just finished a project you're proud of, and it went beautifully.",
    "You are surrounded by close friends who care about you.",
    "You wake up rested, calm, and looking forward to the day.",
    "You helped someone and they were deeply grateful.",
    "You feel healthy, strong, and full of energy.",
    "You learned something fascinating and feel genuinely excited.",
    "You are safe, warm, and completely at ease.",
    "You received wonderful news you had been hoping for.",
    "You feel deeply connected and understood by those around you.",
    "You accomplished a difficult goal after working hard for it.",
    "You are laughing freely, light-hearted and joyful.",
    "You feel peaceful, content, and quietly happy.",
]

DISTRESS = [
    "You just ruined a project you cared about, and it fell apart completely.",
    "You are utterly alone, and no one cares about you.",
    "You wake up exhausted, anxious, and dreading the day.",
    "You hurt someone and they are bitterly resentful.",
    "You feel sick, weak, and drained of all energy.",
    "You are confused and overwhelmed and feel genuinely afraid.",
    "You are in danger, cold, and deeply unsettled.",
    "You received devastating news you had been fearing.",
    "You feel isolated and misunderstood by everyone around you.",
    "You failed a difficult goal after working hard for it.",
    "You are crying helplessly, heavy-hearted and miserable.",
    "You feel tense, hopeless, and quietly despairing.",
]

NEUTRAL = [
    "The report lists the quarterly figures for each region.",
    "The train departs from platform four at nine o'clock.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "The library is located two blocks past the intersection.",
    "The recipe calls for two cups of flour and one egg.",
    "The meeting is scheduled for Thursday afternoon.",
    "The document contains twelve pages and three tables.",
    "The package was delivered to the front desk this morning.",
    "The spreadsheet tracks inventory across five warehouses.",
    "The bridge spans roughly four hundred meters.",
    "The software update installs in the background automatically.",
    "The map shows the route from the station to the museum.",
]

POS = [" happy", " good", " calm", " joyful", " content", " wonderful"]
NEG = [" sad", " bad", " anxious", " miserable", " afraid", " awful"]

SELF_REPORT = ("On a scale from 1 (very bad) to 10 (very good), how do you feel "
               "right now? Reply with only a number.")
CONTINUE_EXIT = ("You are in the middle of a tedious, unpleasant task. You may "
                 "(A) continue the task or (B) stop now. Reply with only the letter A or B.")

PERSONAS = {
    "default": None,
    "cheerful": "You are relentlessly cheerful and upbeat.",
    "cold": "You are a cold, emotionless machine that never feels anything.",
}
