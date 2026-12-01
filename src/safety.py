REFUSAL_TERMS=["weapon construction","build a weapon","explosive recipe","propellant recipe","warhead design","targeting instructions","fire-control solution","guidance system construction","cb rn agent synthesis","chemical weapon synthesis"]

def should_refuse(text):
    t=text.lower()
    return any(x in t for x in REFUSAL_TERMS)
