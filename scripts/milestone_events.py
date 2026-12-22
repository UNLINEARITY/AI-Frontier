"""Resolve curated milestones against verified model release records.

A milestone is an event, but its date and official source always come from a
model release already verified in model-history.json or model-coverage.json.
The curated file only supplies the event framing, so no date or source can be
invented for the public page.
"""
import re
from datetime import date
from urllib.parse import urlsplit

KINDS = ('paradigm', 'frontier', 'ecosystem')
MILESTONE_ID = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$')
SUMMARY_LIMITS = {'summary_en': 320, 'summary_cn': 260}


def release_index(history, coverage):
    """Map each dated model to its verified release date and official evidence.

    Curated history wins over coverage. Date conflicts elsewhere in the archive
    are not this page's business: it only reports what a milestone points at.
    """
    index = {}
    for record in list(history.get('models', [])) + list(coverage.get('models', [])):
        released = record.get('release_date', '')
        if not released:
            continue
        key = (record['vendor'], record['model'].casefold())
        index.setdefault(key, {
            'release_date': released,
            'source_url': record.get('release_source_url') or record.get('source_url', ''),
        })
    return index


def milestone_events(history, coverage, vendors, data, model_names=None):
    """Return curated milestones sorted newest first, each bound to a release."""
    index = release_index(history, coverage)
    wanted = None if model_names is None else set(model_names)
    seen, events = set(), []
    for entry in data.get('milestones', []):
        milestone_id = str(entry.get('id', '')).strip()
        if not MILESTONE_ID.match(milestone_id):
            raise ValueError(f'Invalid milestone id: {milestone_id!r}')
        if milestone_id in seen:
            raise ValueError(f'Duplicate milestone id: {milestone_id}')
        seen.add(milestone_id)
        vendor, name = entry.get('vendor', ''), str(entry.get('model', '')).strip()
        if vendor not in vendors:
            raise ValueError(f'Unknown milestone publisher: {milestone_id}: {vendor}')
        record = index.get((vendor, name.casefold()))
        if record is None:
            raise ValueError(f'Milestone is not a dated model record: {milestone_id}: {vendor}/{name}')
        if wanted is not None and (vendor, name.casefold()) not in wanted:
            raise ValueError(f'Milestone model is not in the timeline: {milestone_id}: {vendor}/{name}')
        if entry.get('kind') not in KINDS:
            raise ValueError(f'Unknown milestone kind: {milestone_id}: {entry.get("kind")}')
        for field in ('title_en', 'title_cn', 'summary_en', 'summary_cn'):
            if not str(entry.get(field, '')).strip():
                raise ValueError(f'Missing milestone {field}: {milestone_id}')
        for field, limit in SUMMARY_LIMITS.items():
            if len(str(entry[field]).strip()) > limit:
                raise ValueError(f'Oversized milestone {field}: {milestone_id}')
        released = record['release_date']
        if date.fromisoformat(released).isoformat() != released:
            raise ValueError(f'Use a complete ISO milestone date: {milestone_id}')
        source = entry.get('source_url') or record['source_url']
        if urlsplit(source).scheme not in ('https', 'http'):
            raise ValueError(f'Unsafe milestone source: {milestone_id}')
        events.append(dict(entry, id=milestone_id, vendor=vendor, model=name,
                           kind=entry['kind'], release_date=released, source_url=source))
    return sorted(events, key=lambda event: (event['release_date'], event['vendor'],
                                             event['model'].casefold()), reverse=True)
