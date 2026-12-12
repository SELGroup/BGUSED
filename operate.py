from prompt.extractor_prompt import *
from openai import AsyncOpenAI
import asyncio
from typing import Dict, List
import html
from utils import *


BASE_URL = ""
API_KEY  = ""
MODEL = ""

MAX_CONCURRENCY = 512
TUPLE_DELIMITER = "||"
RECORD_DELIMITER = "&&"
client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)


async def _jitter_backoff(attempt: int, base: float = 0.8, cap: float = 6.0):
    delay = min(cap, base * (2 ** max(0, attempt - 1)))
    await asyncio.sleep(delay * (0.5 + random.random()))


async def _chat_complete(messages: List[Dict[str, str]]) -> str:
    MAX_RETRIES = 3
    for attempt in range(1, MAX_RETRIES+1):
        try:
            resp = await asyncio.wait_for(client.chat.completions.create(model=MODEL, messages=messages), timeout=180)
            content = (resp.choices[0].message.content or "")
            return content
        except Exception:
            if attempt < MAX_RETRIES:
                await _jitter_backoff(attempt)
            else:
                raise


def clean_str(s):
    result = html.unescape(s.strip())
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)


def clean_int_field(value):
    cleaned = clean_str(str(value)).strip("`'\" \t\r\n")
    match = re.search(r"\d+", cleaned)
    if not match:
        raise ValueError(f"No integer found in {value!r}")
    return match.group(0)


def clean_entity_record(record, record_delim):
    cleaned = clean_str(str(record)).strip()
    cleaned = re.sub(r"^```(?:\w+)?|```$", "", cleaned).strip()
    cleaned = re.sub(r"^[>*+-]\s*", "", cleaned).strip()
    while record_delim and cleaned.startswith(record_delim):
        cleaned = cleaned[len(record_delim):].lstrip()
    cleaned = cleaned.strip("()[]{} \t\r\n")
    while record_delim and cleaned.startswith(record_delim):
        cleaned = cleaned[len(record_delim):].lstrip()
    while record_delim and cleaned.endswith(record_delim):
        cleaned = cleaned[:-len(record_delim)].rstrip()
    return cleaned.strip()


def normalize_record_attributes(attrs, tuple_delim):
    attrs = [clean_str(str(attr)).strip("`'\" \t\r\n") for attr in attrs]
    if len(attrs) > 4:
        attrs = [attrs[0], tuple_delim.join(attrs[1:-2]), attrs[-2], attrs[-1]]
    if len(attrs) == 4:
        attrs[0] = clean_int_field(attrs[0])
        attrs[3] = clean_int_field(attrs[3])
        attrs[1] = clean_str(attrs[1])
        attrs[2] = clean_str(attrs[2]).strip("()[]{}")
    return attrs


class Extractor:
    def __init__(self, args):
        self.args = args
        self._system_prompt = EXTRACTOR_SYSTEM_PROMPT
        self._user_prompt = EXTRACTOR_USER_PROMPT

    async def __call__(self, tweets, df):
        pv = {"tuple_delimiter": TUPLE_DELIMITER,
            "record_delimiter": RECORD_DELIMITER,
            "entity_types": ", ".join(EXTRACTOR_ENTITY_TYPES),
            "language": self.args.language}

        self.df = df
        id2t = {t[0]: t for t in tweets}

        t2ent_set = defaultdict(set)
        t2ent = defaultdict(list)

        batch_results = await self._run_batches(tweets, pv, batch_size=self.args.extract_batch_size)
        retry_id = self._process_results(batch_results, pv["tuple_delimiter"], pv["record_delimiter"], t2ent_set, t2ent, id2t)

        for _ in range(self.args.max_gleanings):
            if not retry_id:
                return t2ent
            retry_tweets = [id2t[i] for i in sorted(retry_id)]
            retry_results = await self._run_batches(retry_tweets, pv, batch_size=self.args.extract_batch_size)
            retry_id = self._process_results(retry_results, pv["tuple_delimiter"], pv["record_delimiter"], t2ent_set, t2ent, id2t)

        return t2ent

    async def _run_batches(self, tweets, pv, batch_size):
        batches = [tweets[i:i + batch_size] for i in range(0, len(tweets), batch_size)]
        tasks = [self._process_batch(batch, pv) for batch in batches]
        results = []
        for i in range(0, len(tasks), MAX_CONCURRENCY):
            chunk = tasks[i:i + MAX_CONCURRENCY]
            chunk_results = await asyncio.gather(*chunk, return_exceptions=True)
            for r in chunk_results:
                if isinstance(r, Exception):
                    continue
                results.append(r)
        return results

    async def _process_batch(self, batch, pv):
        parts = [f"* {b[0]}: {b[1]}" for b in batch]
        base_message = [
            {"role": "system", "content": self._system_prompt.format(**pv)},
            {"role": "user", "content": self._user_prompt.format(entity_types=pv["entity_types"], input_text="\n".join(parts))}
        ]
        response = await _chat_complete(base_message)
        return response

    def _process_results(self, batch_results, tuple_delim, record_delim, t2ent_set, t2ent, id2t):

        for br in batch_results:
            results = br.strip()
            if not results:
                print(f'Empty Entity Extraction Response: {br!r}')
                continue
            if clean_str(results).strip().lower() == "none":
                continue
            records = self._iter_entity_records(results, tuple_delim, record_delim)
            for rc in records:
                rc = clean_entity_record(rc, record_delim)
                if clean_str(rc).strip().lower() == "none":
                    continue
                rc_attributes = rc.split(tuple_delim)
                try:
                    rc_attributes = normalize_record_attributes(rc_attributes, tuple_delim)
                except (ValueError, TypeError):
                    print(f'Failed Entity Description Response: {rc_attributes}')
                    continue

                if len(rc_attributes) != 4:
                    print(f'Undefined Entity Extraction Response: {rc_attributes}')
                    continue

                try:
                    tweet_index = int(rc_attributes[0])
                    importance_score = int(rc_attributes[3])
                except (ValueError, TypeError):
                    print(f'Failed Entity Description Response: {rc_attributes}')
                    continue

                if not 0 <= tweet_index < len(self.df):
                    print(f'Failed Entity Description Response: {rc_attributes}')
                    continue
                if not 0 <= importance_score <= 100:
                    print(f'Invalid importance score: {rc_attributes}')
                    continue

                _name_raw = rc_attributes[1]
                if record_delim == "&&":
                    _name_raw = re.sub(r"(?<=\w)&&(?=\w)", "&", _name_raw)
                _name = clean_str(_name_raw)
                _type = clean_str(rc_attributes[2])

                if (_name, _type) not in t2ent_set[tweet_index]:
                    t2ent_set[tweet_index].add((_name, _type))
                    t2ent[tweet_index].append(
                        {
                            "entity_name": _name,
                            "entity_type": _type,
                            "importance_score": importance_score,
                        }
                    )

        ent_relation = defaultdict(list)
        for idx, ent_list in t2ent.items():
            for ent in ent_list:
                ent_relation[(ent["entity_name"], ent["entity_type"])].append(idx)
        connected = defaultdict(bool)
        for ent, ids in ent_relation.items():
            if len(ids) >= 2:
                for tid in ids:
                    connected[tid] = True
        retry_id = {idx for idx in id2t if not connected[idx]}
        return retry_id

    def _iter_entity_records(self, results, tuple_delim, record_delim):
        parenthesized = [
            r.strip()
            for r in re.findall(r"\(([^()]*)\)", results)
            if len(r.strip().split(tuple_delim)) == 4
        ]
        if parenthesized:
            return parenthesized

        return [r.strip() for r in results.split(record_delim) if r.strip()]

