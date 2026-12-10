"""Session-local speaking tempo commands, independent of the language model."""
import re

SPEECH_RATES = {"slow": "Медленный", "normal": "Нормальный", "fast": "Быстрый"}


def normalized(text):
    value = re.sub(r"[.,!?…:;]", " ", text.casefold().replace("ё", "е"))
    value = re.sub(r"\bпожалуйста\b", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def speech_rate_status(text):
    value = normalized(text)
    return bool(re.fullmatch(r"(?:а |и |ты |вы )*(?:(?:сейчас (?:медленно |быстро |нормально )?(?:говоришь|говорите|отвечаешь))|(?:как(?:ой|ая) (?:сейчас )?(?:темп|скорость)(?: речи| у тебя)?))", value))


def speech_rate_command(text, current="normal"):
    value = normalized(text)
    if re.search(r"\b(не|нет)\b", value):
        return None
    # Natural short requests, including ASR's omitted question mark and polite fillers.
    if not speech_rate_status(text):
        allowed = r"ты|вы|и|а|да|ну|же|давай|можешь|можете|можно|еще|чуть|немного|самый|самую|самое|на|в|с|пожалуйста|регулируется|(?:темп|режим|скорость|скорости)|говор(?:и|ить|ишь|ите)|отвеча(?:й|ть|ешь)|озвучива(?:й|ть|ешь)|чита(?:й|ть|ешь)|рассказыва(?:й|ть)|включ(?:и|ить|им|ите)|переключ(?:и|ись|ить|им|итесь)|сдела(?:й|ть|ем)|установ(?:и|ить)|выб(?:ери|рать)|медленн(?:о|ее|ый|ую|ом)|помедленнее|быстр(?:о|ее|ый|ую|ом)|побыстрее|обычн(?:о|ый|ую|ом)|нормальн(?:о|ый|ую|ом)|темпе"
        words = value.split()
        intent = bool(re.search(r"говор|отвеч|озвуч|чита|включ|переключ|сдела|установ|выбери|темп|режим|скорост|самый|медленнее|быстрее|помедленнее|побыстрее", value))
        if intent and words and len(words) <= 14 and all(re.fullmatch(allowed, word) for word in words):
            if re.search(r"\b(?:медленнее|помедленнее|быстрее|побыстрее)\b", value):
                modes = list(SPEECH_RATES)
                offset = -1 if "медленнее" in value else 1
                return modes[max(0, min(2, modes.index(current) + offset))]
            if re.search(r"\bмедленн(?:о|ый|ую|ом)\b", value):
                return "slow"
            if re.search(r"\bбыстр(?:о|ый|ую|ом)\b", value):
                return "fast"
            if re.search(r"\b(?:обычн|нормальн)(?:о|ый|ую|ом)\b", value):
                return "normal"
    value = re.sub(r"^(?:давай |можешь |можно )", "", value)
    action = r"(?:говори(?:ть)?|отвечай|читай|озвучивай|рассказывай)"
    target = r"(?:чуть |немного )?(медленнее|помедленнее|быстрее|побыстрее|медленно|быстро|нормально|обычно|в обычном темпе|в нормальном темпе)"
    match = re.fullmatch(action + r" " + target, value) or re.fullmatch(target + r" " + action, value)
    if match:
        choice = match.group(1)
        if choice in ("медленнее", "помедленнее", "быстрее", "побыстрее"):
            modes = list(SPEECH_RATES)
            index = modes.index(current)
            return modes[max(0, min(2, index + (-1 if "медленнее" in choice else 1)))]
        return "slow" if choice == "медленно" else "fast" if choice == "быстро" else "normal"
    match = re.fullmatch(r"(?:включи|выбери|установи|сделай|переключи(?:сь)?(?: на)?)(?: темп| скорость| режим)? (медленн\w*|нормальн\w*|обычн\w*|быстр\w*)(?: темп| скорость| режим)?", value)
    if match:
        return "slow" if match.group(1).startswith("медленн") else "fast" if match.group(1).startswith("быстр") else "normal"
    return None
