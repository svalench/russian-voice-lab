"""Actual local retrieval evaluation on paraphrases; no model API or microphone."""
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from voice_lab.knowledge import KnowledgeIndex

CASES = [
    ("Над машиной висят трубы отопления, что можно поставить на гараж?", "ceiling-obstacles"),
    ("Что из гаражных лучше держит тепло?", "sectional-series"),
    ("Какие ворота теплее для гаража с отоплением?", "sectional-series"),
    ("Чем рулонные отличаются от тех, которые уходят наверх?", "garage-opening"),
    ("На уже стоящие ворота можно только мотор поставить?", "drive-types"),
    ("Серия Левигато это для моего секционного гаража?", "levigato"),
    ("Какой вариант рольставней лучше для защиты дачи от взлома?", "window-series"),
    ("Окна выходят на солнце, в комнатах печёт. Помогут рольставни?", "window-sun"),
    ("Я сам рулеткой окно промерю для изготовления роллет, можно?", "window-measure"),
    ("Ремонт в доме уже закончен, можно ещё поставить роллеты?", "window-hidden-box"),
    ("Между воротами и забором короткий простенок, откатные поместятся?", "sliding-space"),
    ("Чем распашные отличаются по месту для открывания?", "swing-space"),
    ("Расскажи, какие виды откатных ворот у вас бывают?", "sliding-range"),
    ("Чем можно заполнить откатные ворота кроме сэндвича?", "sliding-infill"),
    ("Можно купить голый каркас откатных и зашить своим профнастилом?", "sliding-empty"),
    ("Хочу ворота жалюзи, чтобы с улицы не видели двор. Что это?", "sliding-louver"),
    ("Можно распашные ворота открывать наружу, а не во двор?", "swing-direction"),
    ("Можно ли вымыть калитку обычным средством без сильной химии?", "entrance-care"),
    ("Нужен забор в таком же стиле как въездные ворота. Есть варианты?", "fence-sections"),
    ("Можно встроить калитку прямо в секционные гаражные ворота?", "garage-options"),
    ("Можно сделать рисунок на гаражных воротах цифровой печатью?", "garage-design"),
    ("Нужна дверь сбоку гаража, чтобы заходить пешком без подъёма ворот. Есть такое?", "garage-side-door"),
    ("Что такое панорамные ворота для автосалона?", "panoramic"),
    ("Ротео подойдёт для откатной створки?", "drive-sliding"),
    ("Амбо ставят на распашные ворота или на секционные?", "drive-swing"),
    ("Можно открывать въездные ворота телефоном через Wi-Fi?", "drive-smart"),
    ("Зачем воротам фотоэлементы и мигающая лампа?", "drive-safety"),
    ("Как открывать роллетные ворота, когда выключили электричество?", "roller-emergency"),
    ("Что представляет собой пергола над террасой?", "pergola"),
    ("Пергола может стоять отдельно или обязательно крепить к дому?", "pergola-layout"),
    ("Что такое ZIP штора от солнца и комаров?", "sun-zip"),
    ("Можно поставить внешнюю солнцезащиту на тросах без боковых направляющих?", "sun-cable"),
    ("Какие промышленные ворота выбрать для производства?", "industrial-series"),
    ("Есть ворота для автомойки, где постоянно влажно?", "industrial-humidity"),
    ("Как погрузчик попадёт с рампы в грузовик, нужен доклевеллер?", "dock-leveler"),
    ("Что такое докшелтер вокруг кузова грузовика?", "dock-shelter"),
    ("Чем шлагбаум отличается от обычных ворот на въезд парковки?", "barrier"),
    ("Привет, нужны гаражные ворота в Минске", None),
    ("Я сам в Минске, а ставить надо в Борисове", None),
    ("Расскажи про борщ", None),
    ("Как лечить простуду?", None),
    ("Что нового в политике?", None),
    ("Сколько стоят роллеты?", None),
    ("Есть ли скидки на автоматику и когда доставка?", None),
]

index = KnowledgeIndex()
rows = []
for text, expected in CASES:
    result = index.search(text)
    ids = [m["id"] for m in result["matches"]]
    rows.append({"query": text, "expected": expected, "ids": ids, "ok": expected in ids if expected else not ids,
                 "search_ms": result["search_ms"], "searched": result["searched"], "top_score": result.get("top_score")})
latencies = [index.search(text)["search_ms"] for _ in range(3) for text, expected in CASES if expected]
report = {"records": len(index.records), "model": index.metadata["model"], "real_local_embeddings": True,
          "cases": rows, "passed": sum(r["ok"] for r in rows), "count": len(rows),
          "warm_search_ms": {"median": round(statistics.median(latencies), 2), "min": min(latencies), "max": max(latencies)}}
output = ROOT / ".cache/knowledge/evaluation.json"
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
if not all(r["ok"] for r in rows):
    sys.exit(1)
