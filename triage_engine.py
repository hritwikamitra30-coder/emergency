"""Acoustic tone analysis and semantic emergency triage engine.

Combines vocal/acoustic features (loudness, pitch brightness, energy variance,
speech pace) with spoken transcript semantics to classify urgency, detect the
caller's emotional tone, and generate both structured text guidance and
tone-adaptive spoken audio scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any


@dataclass(frozen=True)
class EmergencyProtocol:
    """Definition of a matched emergency category and its response guidance."""

    category_id: str
    title: str
    base_severity: int  # 0..100
    keywords: tuple[str, ...]
    phrases: tuple[str, ...]
    immediate_steps: tuple[str, ...]
    do_not_do: tuple[str, ...]
    call_recommendation: str
    emergency_numbers: tuple[str, ...]


PROTOCOLS: tuple[EmergencyProtocol, ...] = (
    EmergencyProtocol(
        category_id="cardiac",
        title="Suspected Cardiac Emergency",
        base_severity=96,
        keywords=(
            "heart",
            "chest",
            "cardiac",
            "crushing",
            "palpitations",
            "angina",
            "pulse",
        ),
        phrases=(
            "chest pain",
            "heart attack",
            "left arm",
            "tightness in chest",
            "pressure in chest",
            "no pulse",
            "stopped breathing",
        ),
        immediate_steps=(
            "Call emergency medical services immediately (112 / 911 / 108) and put your phone on speaker.",
            "Have the person sit upright or rest in a comfortable half-sitting position; loosen tight clothing around the neck and chest.",
            "Keep the person completely still and calm; do not let them walk or exert themselves.",
            "If the person is conscious, not allergic, and a dispatcher or prior medical advice permits, chew one regular aspirin (300 mg) slowly.",
            "If the person becomes unresponsive and stops breathing normally, start hands-only CPR: push hard and fast in the center of the chest (100 to 120 compressions per minute) and send someone for an AED.",
        ),
        do_not_do=(
            "Do NOT let the person drive themselves to the hospital.",
            "Do NOT give food, water, or aspirin if the person is unconscious or allergic.",
            "Do NOT leave the person unattended.",
        ),
        call_recommendation="CALL EMERGENCY SERVICES IMMEDIATELY",
        emergency_numbers=("112", "911", "108"),
    ),
    EmergencyProtocol(
        category_id="breathing_choking",
        title="Breathing Distress / Choking / Allergic Reaction",
        base_severity=94,
        keywords=(
            "choking",
            "breathe",
            "breathing",
            "suffocating",
            "asthma",
            "inhaler",
            "anaphylaxis",
            "swelling",
            "throat",
            "airway",
            "gasping",
        ),
        phrases=(
            "can't breathe",
            "cannot breathe",
            "hard to breathe",
            "shortness of breath",
            "throat closing",
            "allergic reaction",
            "something stuck",
        ),
        immediate_steps=(
            "Call emergency services right away if lips turn bluish, speech is broken, or breathing is rapidly worsening.",
            "If choking and unable to cough or speak: stand behind the person and deliver 5 firm back blows between the shoulder blades, followed by 5 abdominal thrusts (Heimlich maneuver), alternating until the airway clears.",
            "If this is a severe allergic reaction with swelling or hives and an epinephrine auto-injector (EpiPen) is available, administer it into the outer mid-thigh immediately.",
            "If the person has prescribed asthma rescue medication, help them sit upright and take their inhaler.",
            "Keep the airway open and stay on speaker with emergency dispatch.",
        ),
        do_not_do=(
            "Do NOT lay someone having breathing trouble flat on their back unless they are unconscious and need CPR.",
            "Do NOT reach blindly into the throat with fingers if you cannot clearly see the object.",
            "Do NOT offer drinks while someone is actively choking.",
        ),
        call_recommendation="CALL EMERGENCY SERVICES IMMEDIATELY",
        emergency_numbers=("112", "911", "108"),
    ),
    EmergencyProtocol(
        category_id="unconscious_stroke_seizure",
        title="Unconsciousness / Seizure / Suspected Stroke",
        base_severity=93,
        keywords=(
            "unconscious",
            "unresponsive",
            "fainted",
            "seizure",
            "convulsion",
            "stroke",
            "slurred",
            "drooping",
            "collapsed",
            "coma",
        ),
        phrases=(
            "won't wake up",
            "passed out",
            "face drooping",
            "arm weakness",
            "slurred speech",
            "having a seizure",
        ),
        immediate_steps=(
            "Call emergency services immediately and note the exact time symptoms started.",
            "Check for normal breathing. If breathing normally but unresponsive, gently roll the person onto their side into the recovery position to keep the airway clear.",
            "If having a seizure: clear hard or sharp objects away, place something soft under the head, and time the seizure.",
            "If stroke is suspected, check FAST: Face drooping, Arm weakness, Speech difficulty — tell dispatch immediately.",
            "If the person is not breathing or only gasping, begin CPR immediately.",
        ),
        do_not_do=(
            "Do NOT put anything in the person's mouth during a seizure.",
            "Do NOT restrain their movements during a seizure.",
            "Do NOT give food, water, or oral medication to an unresponsive or stroke-affected person.",
        ),
        call_recommendation="CALL EMERGENCY SERVICES IMMEDIATELY",
        emergency_numbers=("112", "911", "108"),
    ),
    EmergencyProtocol(
        category_id="bleeding_trauma",
        title="Severe Bleeding / Physical Trauma",
        base_severity=88,
        keywords=(
            "bleeding",
            "blood",
            "cut",
            "wound",
            "stab",
            "fracture",
            "broken",
            "injury",
            "laceration",
            "hemorrhage",
            "gash",
        ),
        phrases=(
            "won't stop bleeding",
            "heavy bleeding",
            "a lot of blood",
            "deep cut",
            "broken bone",
            "head injury",
        ),
        immediate_steps=(
            "If bleeding is heavy, spurting, or won't stop after several minutes, call emergency services immediately.",
            "Apply firm, continuous direct pressure directly onto the wound using a clean cloth, sterile gauze, or clothing.",
            "If blood soaks through the cloth, do NOT remove it — place another clean pad on top and keep pressing firmly.",
            "Have the injured person lie down to prevent fainting and keep them warm with a jacket or blanket.",
            "If a bone fracture or neck/spine injury is suspected, keep the injured area completely still and wait for paramedics.",
        ),
        do_not_do=(
            "Do NOT pull out any impaled or embedded object — stabilize around it instead.",
            "Do NOT remove the original dressing once applied, as that disrupts clotting.",
            "Do NOT move someone with suspected neck, back, or head trauma unless there is immediate danger like fire.",
        ),
        call_recommendation="CALL EMERGENCY SERVICES IF BLEEDING IS SEVERE",
        emergency_numbers=("112", "911", "108"),
    ),
    EmergencyProtocol(
        category_id="fire_gas",
        title="Fire / Smoke / Gas Leak Hazard",
        base_severity=95,
        keywords=(
            "fire",
            "smoke",
            "flames",
            "burning",
            "gas",
            "explosion",
            "fumes",
            "carbon",
            "monoxide",
            "grease",
        ),
        phrases=(
            "gas leak",
            "smell gas",
            "on fire",
            "kitchen fire",
            "grease fire",
            "smoke alarm",
            "trapped in fire",
        ),
        immediate_steps=(
            "Evacuate everyone from the building immediately and call the fire department / emergency services from outside.",
            "If there is smoke, stay low to the ground where air is cleaner and cover your nose and mouth with a cloth.",
            "If it is a small contained pan/grease fire and safe to act while exiting: turn off the heat and slide a metal lid over the pan — if it spreads at all, leave immediately and close doors behind you.",
            "Before opening any closed door, feel it with the back of your hand; if hot, use an alternate exit.",
            "If you smell gas, leave immediately and keep doors open on your way out; call emergency services from outside.",
        ),
        do_not_do=(
            "NEVER pour water on a grease, oil, or electrical fire.",
            "Do NOT flip light switches, unplug appliances, or light matches if you smell gas.",
            "Do NOT use elevators or go back inside for belongings.",
        ),
        call_recommendation="EVACUATE AND CALL FIRE SERVICES IMMEDIATELY",
        emergency_numbers=("112", "911", "101"),
    ),
    EmergencyProtocol(
        category_id="electrical",
        title="Electrical Shock / Downed Power Hazard",
        base_severity=90,
        keywords=(
            "electrocuted",
            "electric",
            "electrical",
            "shock",
            "wire",
            "voltage",
            "powerline",
            "sparking",
        ),
        phrases=(
            "electric shock",
            "power line",
            "live wire",
            "got shocked",
        ),
        immediate_steps=(
            "Call emergency services immediately, especially if high voltage is involved or the person collapsed.",
            "Turn off the main power source at the breaker panel BEFORE approaching or touching the person.",
            "If it is a downed outdoor power line, stay at least 10 meters (35 feet) away and keep others back.",
            "Once the power is confirmed off, check responsiveness and breathing; start CPR if the person is not breathing.",
            "Cover electrical burns loosely with a sterile, non-fluffy dressing while waiting for paramedics.",
        ),
        do_not_do=(
            "Do NOT touch a person who is still in contact with a live electrical source.",
            "Do NOT use wet or metal objects near an active electrical hazard.",
            "Do NOT apply ice, butter, or ointments to electrical burns.",
        ),
        call_recommendation="DISCONNECT POWER & CALL EMERGENCY SERVICES",
        emergency_numbers=("112", "911", "108"),
    ),
    EmergencyProtocol(
        category_id="poison_overdose",
        title="Poisoning / Chemical Exposure / Overdose",
        base_severity=89,
        keywords=(
            "poison",
            "poisoning",
            "overdose",
            "swallowed",
            "chemical",
            "bleach",
            "pesticide",
            "toxic",
            "pills",
            "naloxone",
            "narcan",
        ),
        phrases=(
            "swallowed poison",
            "took too many",
            "chemical burn",
            "in eyes",
        ),
        immediate_steps=(
            "Call emergency services or Poison Control immediately and keep the container, bottle, or label nearby to report the exact substance.",
            "If the person is unconscious, having seizures, or struggling to breathe, call emergency services right away.",
            "If an opioid overdose is suspected and naloxone (Narcan) is available, administer it immediately and place the person in the recovery position.",
            "If chemicals splashed on skin or eyes, flush continuously with cool running water for at least 15 to 20 minutes while removing contaminated clothing.",
        ),
        do_not_do=(
            "Do NOT induce vomiting unless explicitly instructed by Poison Control or a medical professional.",
            "Do NOT give food, milk, or neutralizing liquids without medical instruction.",
        ),
        call_recommendation="CALL EMERGENCY / POISON CONTROL IMMEDIATELY",
        emergency_numbers=("112", "911", "1-800-222-1222"),
    ),
    EmergencyProtocol(
        category_id="road_accident",
        title="Vehicle Collision / Road Emergency",
        base_severity=84,
        keywords=(
            "crash",
            "accident",
            "collision",
            "car",
            "highway",
            "trapped",
            "airbag",
            "wreck",
            "motorcycle",
        ),
        phrases=(
            "car crash",
            "car accident",
            "hit by a car",
            "fender bender",
            "road accident",
        ),
        immediate_steps=(
            "Check for immediate hazards such as traffic, leaking fuel, or fire; turn on hazard lights and move to a safe spot off the roadway if safe to do so.",
            "Call emergency services if anyone is injured, trapped, disoriented, or if traffic is blocked.",
            "Check on occupants without moving anyone who complains of neck, back, or severe pain unless there is fire or imminent danger.",
            "Apply firm pressure to any visible bleeding with clean cloth.",
            "Exchange details and document location landmarks once everyone is safe and medical help is on the way.",
        ),
        do_not_do=(
            "Do NOT pull injured passengers from a vehicle unless there is fire, smoke, or submersion risk.",
            "Do NOT stand in active traffic lanes.",
        ),
        call_recommendation="SECURE SCENE & CALL EMERGENCY SERVICES IF INJURED",
        emergency_numbers=("112", "911", "100"),
    ),
    EmergencyProtocol(
        category_id="safety_threat",
        title="Personal Safety Threat / Immediate Danger",
        base_severity=92,
        keywords=(
            "attack",
            "intruder",
            "stalker",
            "threat",
            "weapon",
            "danger",
            "assault",
            "break-in",
            "violence",
            "unsafe",
        ),
        phrases=(
            "someone is breaking in",
            "following me",
            "help me",
            "in danger",
            "threatening me",
        ),
        immediate_steps=(
            "Get to a secure, lockable room or well-lit public space with other people immediately.",
            "Call local police / emergency services (112 / 911 / 100); if unsafe to speak aloud, stay silent on the line or use SOS/text-to-911 where supported.",
            "Mute your phone ringer and notifications if hiding.",
            "Share your live location with a trusted contact or emergency dispatcher if safe.",
        ),
        do_not_do=(
            "Do NOT confront an armed or violent person if escape is possible.",
            "Do NOT reveal your hiding spot.",
        ),
        call_recommendation="SEEK SAFETY & CONTACT POLICE IMMEDIATELY",
        emergency_numbers=("112", "911", "100"),
    ),
    EmergencyProtocol(
        category_id="mental_health_panic",
        title="Acute Panic / Emotional Crisis Support",
        base_severity=72,
        keywords=(
            "panic",
            "panicking",
            "anxious",
            "overwhelmed",
            "hyperventilating",
            "dizzy",
            "scared",
            "crisis",
            "hopeless",
            "self-harm",
            "suicide",
        ),
        phrases=(
            "panic attack",
            "can't calm down",
            "freaking out",
            "hurt myself",
            "end my life",
        ),
        immediate_steps=(
            "You are not alone. Sit down in a safe, quiet spot with both feet flat on the floor.",
            "Follow a slow breathing pace: inhale gently for 4 seconds, hold for 2 seconds, and exhale slowly for 6 seconds.",
            "Ground yourself by naming 5 things you can see, 4 things you can touch, and 3 sounds you can hear.",
            "If you feel at risk of hurting yourself or someone else, contact emergency services or a crisis lifeline right away (988 in US/Canada, 112 in EU/India, or Tele-MANAS 14416 in India).",
            "Reach out to a trusted friend, family member, or healthcare professional to stay with you.",
        ),
        do_not_do=(
            "Do NOT isolate yourself if you feel unsafe.",
            "Do NOT make sudden decisions while in acute distress; focus only on the next few minutes.",
        ),
        call_recommendation="GROUND YOURSELF & REACH CRISIS SUPPORT IF AT RISK",
        emergency_numbers=("988", "112", "14416"),
    ),
    EmergencyProtocol(
        category_id="burn_minor",
        title="Thermal Burn / Minor Injury Care",
        base_severity=56,
        keywords=(
            "burn",
            "burned",
            "scald",
            "sprain",
            "ankle",
            "twist",
            "bruise",
            "dizzy",
            "fever",
            "scrape",
        ),
        phrases=(
            "burned my hand",
            "hot water",
            "twisted ankle",
            "minor burn",
            "mild fever",
        ),
        immediate_steps=(
            "For thermal burns: hold the burned area under cool (not ice-cold) running tap water for 20 minutes.",
            "Gently remove rings, watches, or tight clothing near the burn before swelling starts, unless stuck to the skin.",
            "Loosely cover the burn with clean cling film or a sterile non-stick dressing.",
            "Seek urgent medical care if the burn is larger than the palm of a hand, deep/white/charred, or affects the face, hands, joints, or airway.",
        ),
        do_not_do=(
            "Do NOT apply ice, butter, toothpaste, oil, or raw cotton to a burn.",
            "Do NOT pop blisters.",
        ),
        call_recommendation="APPLY COOLING FIRST AID; SEEK CARE IF SEVERE",
        emergency_numbers=("112", "911", "108"),
    ),
)

HIGH_URGENCY_WORDS = frozenset(
    {
        "emergency",
        "urgent",
        "immediately",
        "now",
        "help",
        "please",
        "fast",
        "severe",
        "critical",
        "dying",
        "unconscious",
        "blood",
        "fire",
        "choking",
        "trapped",
        "pain",
        "screaming",
        "hurry",
    }
)

CALM_LOW_WORDS = frozenset(
    {
        "minor",
        "small",
        "mild",
        "little",
        "okay",
        "stable",
        "conscious",
        "alert",
        "check",
        "question",
        "advice",
        "yesterday",
        "slowly",
    }
)

MODIFIER_WORDS = frozenset(
    {
        "can't",
        "cannot",
        "won't",
        "no",
        "not",
        "unable",
        "stopped",
        "very",
        "extremely",
        "barely",
        "hardly",
    }
)

# Precompute keyword -> (protocol_title, base_severity) map for per-word explanation
_KEYWORD_PROTOCOL_MAP: dict[str, tuple[str, int]] = {}
for _proto in PROTOCOLS:
    for _kw in _proto.keywords:
        existing = _KEYWORD_PROTOCOL_MAP.get(_kw)
        if existing is None or _proto.base_severity > existing[1]:
            _KEYWORD_PROTOCOL_MAP[_kw] = (_proto.title, _proto.base_severity)


def analyze_words(transcript: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Analyze every spoken/typed word in order for urgency signals and protocol cues."""
    raw_words = re.findall(r"[A-Za-z0-9'-]+", transcript or "")
    lower_full = (transcript or "").lower()

    phrase_tokens: set[str] = set()
    for proto in PROTOCOLS:
        for phrase in proto.phrases:
            if phrase in lower_full:
                phrase_tokens.update(re.findall(r"[a-z0-9'-]+", phrase))

    analyzed: list[dict[str, Any]] = []
    urgent_hits: list[str] = []
    category_hits: list[str] = []
    calm_hits: list[str] = []

    for raw in raw_words:
        norm = raw.lower().strip("'-")
        proto_match = _KEYWORD_PROTOCOL_MAP.get(norm)
        is_urgent = norm in HIGH_URGENCY_WORDS
        is_calm = norm in CALM_LOW_WORDS
        is_mod = raw.lower() in MODIFIER_WORDS or norm in MODIFIER_WORDS
        in_phrase = norm in phrase_tokens

        if proto_match and (proto_match[1] >= 88 or is_urgent or in_phrase):
            role = "critical"
            weight = 3
            reason = f"High-priority indicator for {proto_match[0]}"
            category_hits.append(raw)
        elif is_calm:
            role = "calm"
            weight = -1
            reason = "Low-acuity / calming indicator"
            calm_hits.append(raw)
        elif proto_match or in_phrase:
            role = "category"
            weight = 2
            reason = f"Emergency domain cue ({proto_match[0]})" if proto_match else "Matched critical phrase"
            category_hits.append(raw)
        elif is_urgent:
            role = "urgent"
            weight = 2
            reason = "Urgency / distress intensifier"
            urgent_hits.append(raw)
        elif is_mod:
            role = "modifier"
            weight = 1
            reason = "Severity or negation modifier"
        else:
            role = "neutral"
            weight = 0
            reason = "Context word"

        analyzed.append(
            {
                "word": raw,
                "normalized": norm,
                "role": role,
                "weight": weight,
                "category": proto_match[0] if proto_match else None,
                "reason": reason,
            }
        )

    summary = {
        "totalWords": len(analyzed),
        "triggerCount": len(category_hits) + len(urgent_hits),
        "categoryWords": list(dict.fromkeys(category_hits)),
        "urgentWords": list(dict.fromkeys(urgent_hits)),
        "calmWords": list(dict.fromkeys(calm_hits)),
    }
    return analyzed, summary


def _clean_for_natural_speech(text: str) -> str:
    """Convert dense clinical phrasing into natural conversational speech."""
    cleaned = text.replace("112 / 911 / 108", "1 1 2 or 9 1 1")
    cleaned = cleaned.replace("112 / 911 / 101", "1 1 2 or 9 1 1")
    cleaned = cleaned.replace("112 / 911 / 100", "1 1 2 or 9 1 1")
    cleaned = cleaned.replace("Do NOT", "Please do not")
    cleaned = cleaned.replace("NEVER", "Never")
    cleaned = cleaned.replace(" — ", ", ")
    return cleaned.strip()


def build_natural_speech_segments(
    tone_cat: str,
    category_title: str,
    urgency_level: str,
    tone_opening: str,
    steps: list[str],
    do_not_do: list[str],
) -> list[dict[str, Any]]:
    """Build warm, conversational spoken segments with natural pacing pauses."""
    segments: list[dict[str, Any]] = []

    if tone_cat in ("panicked", "shaken"):
        lead = (
            f"{tone_opening.strip()} "
            f"Based on what you told me, this is a {urgency_level.lower()} priority {category_title.lower()}."
        )
    else:
        lead = (
            f"{tone_opening.strip()} "
            f"I've assessed this as {urgency_level.lower()} urgency for {category_title.lower()}."
        )

    segments.append({"text": _clean_for_natural_speech(lead), "stepIndex": -1, "pauseMs": 320})

    transitions = ["First,", "Next,", "Then,", "After that,", "Finally,"]
    for idx, step in enumerate(steps):
        prefix = transitions[idx] if idx < len(transitions) else f"Step {idx + 1},"
        spoken = _clean_for_natural_speech(step)
        # Avoid awkward double prefixes like "First, For thermal burns:"
        segments.append(
            {
                "text": f"{prefix} {spoken[0].lower() + spoken[1:] if len(spoken) > 1 and spoken[0].isupper() and not spoken[:3].isupper() else spoken}",
                "stepIndex": idx,
                "pauseMs": 260,
            }
        )

    if do_not_do:
        warn_text = "One important safety reminder: " + " ".join(
            _clean_for_natural_speech(w) for w in do_not_do
        )
        segments.append({"text": warn_text, "stepIndex": -1, "pauseMs": 200})

    return segments


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def analyze_acoustics(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Compute acoustic distress score and vocal tone profile from audio telemetry."""
    m = metrics or {}
    has_audio = bool(m.get("hasAudio"))

    if not has_audio:
        return {
            "hasAudio": False,
            "acousticScore": 35,
            "toneLabel": "Text-Only Input (No Vocal Telemetry)",
            "toneCategory": "neutral",
            "toneSummary": "No microphone or audio file telemetry was provided; urgency is assessed from the transcript alone.",
            "cues": ["No live vocal pitch, loudness, or cadence measured."],
            "metrics": {
                "peakDb": None,
                "avgRms": None,
                "energyVariance": None,
                "spectralCentroidHz": None,
                "speechRateWpm": None,
                "durationSec": None,
            },
        }

    peak_db = float(m.get("peakDb", -30.0))
    avg_rms = float(m.get("avgRms", 0.05))
    energy_variance = float(m.get("energyVariance", 0.01))
    centroid_hz = float(m.get("spectralCentroidHz", 900.0))
    speech_wpm = float(m.get("speechRateWpm", 125.0))
    duration_sec = float(m.get("durationSec", 0.0))

    # Normalize acoustic indicators onto 0..100 scales:
    # Loudness: -45 dB (quiet) -> 0, -6 dB (shouting/very loud) -> 100
    loudness_score = _clamp(((peak_db + 45.0) / 39.0) * 70.0 + (avg_rms / 0.35) * 30.0)
    # Pitch/brightness: stressed voices shift spectral energy upward (600 Hz calm -> 2200+ Hz tense)
    pitch_score = _clamp(((centroid_hz - 550.0) / 1650.0) * 100.0)
    # Tremor / burstiness: irregular volume spikes indicate gasping, crying, or shouting
    tremor_score = _clamp((energy_variance / 0.045) * 100.0)
    # Speech rate: rapid speech (>155 WPM) signals panic; very slow/halting (<75 WPM) can signal shock/breathlessness
    if speech_wpm >= 135:
        pace_score = _clamp(((speech_wpm - 125.0) / 85.0) * 100.0)
    elif 0 < speech_wpm < 80:
        pace_score = _clamp(((80.0 - speech_wpm) / 55.0) * 65.0)
    else:
        pace_score = 20.0

    acoustic_score = round(
        _clamp(
            0.34 * loudness_score
            + 0.26 * pitch_score
            + 0.22 * tremor_score
            + 0.18 * pace_score
        )
    )

    cues: list[str] = []
    if loudness_score >= 68:
        cues.append(f"Elevated vocal volume (peak {peak_db:.1f} dB) consistent with shouting or urgent projection.")
    elif loudness_score <= 22:
        cues.append(f"Low vocal volume (peak {peak_db:.1f} dB) — could indicate calm speech, whisper, or physical weakness.")

    if pitch_score >= 62:
        cues.append(f"Bright/high spectral centroid ({centroid_hz:.0f} Hz) suggesting vocal strain or heightened arousal.")
    if tremor_score >= 58:
        cues.append("High amplitude fluctuation indicating vocal tremor, ragged breathing, or urgent bursts.")
    if speech_wpm >= 160:
        cues.append(f"Rapid speech cadence (~{speech_wpm:.0f} WPM) associated with acute stress or panic.")
    elif 0 < speech_wpm < 75:
        cues.append(f"Slow or broken cadence (~{speech_wpm:.0f} WPM) which can reflect breathlessness or shock.")

    if not cues:
        cues.append("Steady vocal volume, moderate pitch, and even cadence.")

    if acoustic_score >= 76:
        tone_label = "Panicked / High Vocal Distress"
        tone_category = "panicked"
        tone_summary = "Vocal telemetry shows intense volume, sharp pitch elevation, and rapid or uneven cadence."
    elif acoustic_score >= 58:
        tone_label = "Agitated / Urgent"
        tone_category = "urgent"
        tone_summary = "Voice shows noticeable tension, elevated energy, and pressured delivery."
    elif tremor_score >= 60 and loudness_score < 55:
        tone_label = "Shaken / Tremulous"
        tone_category = "shaken"
        tone_summary = "Voice volume is moderate or subdued, but amplitude fluctuations suggest shock or distress."
    elif acoustic_score >= 40:
        tone_label = "Stressed / Concerned"
        tone_category = "stressed"
        tone_summary = "Moderate vocal tension detected without extreme panic markers."
    else:
        tone_label = "Calm / Controlled"
        tone_category = "calm"
        tone_summary = "Acoustic features indicate steady breathing, controlled volume, and measured pacing."

    return {
        "hasAudio": True,
        "acousticScore": acoustic_score,
        "toneLabel": tone_label,
        "toneCategory": tone_category,
        "toneSummary": tone_summary,
        "cues": cues,
        "metrics": {
            "peakDb": round(peak_db, 1),
            "avgRms": round(avg_rms, 4),
            "energyVariance": round(energy_variance, 4),
            "spectralCentroidHz": round(centroid_hz, 0),
            "speechRateWpm": round(speech_wpm, 0),
            "durationSec": round(duration_sec, 1),
        },
    }


def _score_protocol(transcript_lower: str, tokens: set[str], protocol: EmergencyProtocol) -> int:
    score = 0
    for phrase in protocol.phrases:
        if phrase in transcript_lower:
            score += 4
    for kw in protocol.keywords:
        if kw in tokens:
            score += 2
        elif kw in transcript_lower:
            score += 1
    return score


def analyze_emergency(
    transcript: str,
    acoustic_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine acoustic telemetry and transcript semantics into a full triage response."""
    clean_text = (transcript or "").strip()
    acoustics = analyze_acoustics(acoustic_metrics)

    lower = clean_text.lower()
    tokens = set(re.findall(r"[a-z0-9'-]+", lower))

    best_protocol: EmergencyProtocol | None = None
    best_match_score = 0
    for proto in PROTOCOLS:
        m_score = _score_protocol(lower, tokens, proto)
        if m_score > best_match_score:
            best_match_score = m_score
            best_protocol = proto

    # Self-harm / suicidal ideation escalation check inside mental health
    self_harm_escalation = any(
        phrase in lower
        for phrase in ("hurt myself", "kill myself", "end my life", "suicide", "self-harm")
    )

    urgent_word_hits = len(tokens & HIGH_URGENCY_WORDS)
    calm_word_hits = len(tokens & CALM_LOW_WORDS)
    exclamation_hits = clean_text.count("!")

    if best_protocol is not None:
        semantic_score = best_protocol.base_severity
        if self_harm_escalation and best_protocol.category_id == "mental_health_panic":
            semantic_score = 92
        semantic_score = int(
            _clamp(
                semantic_score
                + min(6, urgent_word_hits * 2)
                - min(10, calm_word_hits * 3)
            )
        )
    else:
        # Generic fallback when no specific emergency category matched
        if not clean_text:
            semantic_score = 45 if acoustics["hasAudio"] else 20
        else:
            semantic_score = int(
                _clamp(
                    38
                    + urgent_word_hits * 11
                    + exclamation_hits * 4
                    - calm_word_hits * 8
                )
            )

    # Fuse semantic severity (dominant for life-safety) with acoustic distress
    if acoustics["hasAudio"]:
        combined_score = round(_clamp(0.72 * semantic_score + 0.28 * acoustics["acousticScore"]))
        # Acoustic high-distress can elevate ambiguous inputs, but never downgrades a critical medical/fire emergency
        if best_protocol and best_protocol.base_severity >= 90:
            combined_score = max(combined_score, best_protocol.base_severity - 3)
    else:
        combined_score = semantic_score

    if combined_score >= 82:
        urgency_level = "CRITICAL"
        urgency_badge = "Immediate Life-Safety Priority"
    elif combined_score >= 62:
        urgency_level = "HIGH"
        urgency_badge = "Urgent Action Required"
    elif combined_score >= 38:
        urgency_level = "MODERATE"
        urgency_badge = "Prompt Assessment & Care"
    else:
        urgency_level = "LOW"
        urgency_badge = "Guided Support / Non-Acute"

    tone_cat = acoustics["toneCategory"]

    # Tone-adaptive opening and TTS speech profile
    if tone_cat in ("panicked", "shaken"):
        tone_opening = (
            "I'm right here with you. Take one slow breath — we will handle this one step at a time. "
        )
        tts_profile = {
            "rate": 0.93,
            "pitch": 1.01,
            "style": "Warm, steady & reassuring",
        }
    elif tone_cat in ("urgent", "stressed"):
        tone_opening = "Stay with me — let's take care of this right now. "
        tts_profile = {
            "rate": 0.98,
            "pitch": 1.0,
            "style": "Clear, calm & composed",
        }
    else:
        tone_opening = "Here is the best next step based on what you shared. "
        tts_profile = {
            "rate": 1.0,
            "pitch": 1.01,
            "style": "Natural, warm & measured",
        }

    if best_protocol is not None:
        category_id = best_protocol.category_id
        category_title = best_protocol.title
        steps = list(best_protocol.immediate_steps)
        do_not_do = list(best_protocol.do_not_do)
        call_rec = best_protocol.call_recommendation
        emergency_numbers = list(best_protocol.emergency_numbers)
    elif not clean_text and acoustics["hasAudio"] and acoustics["acousticScore"] >= 60:
        category_id = "unintelligible_distress"
        category_title = "High-Distress Audio (Unclear Speech)"
        steps = [
            "Your voice sounds distressed, even though the words were not clearly captured.",
            "If someone is in immediate danger, unconscious, bleeding, or there is a fire, call emergency services (112 / 911 / 108) right now.",
            "Move to a safe location, take a slow breath, and state in a few words what happened (for example: chest pain, bleeding, fire, or accident) so I can give exact steps.",
        ]
        do_not_do = [
            "Do NOT delay calling emergency services if there is an immediate life threat.",
        ]
        call_rec = "CALL EMERGENCY SERVICES IF IN IMMEDIATE DANGER"
        emergency_numbers = ["112", "911", "108"]
    else:
        category_id = "general_guidance"
        category_title = "General Urgent / Safety Triage"
        if combined_score >= 62:
            steps = [
                "Pause and ensure the immediate area is safe from traffic, fire, electricity, or hazards.",
                "If anyone is seriously injured, struggling to breathe, or in danger, call local emergency services (112 / 911 / 108) immediately.",
                "Stay with the person, keep them comfortable, and speak or type the main symptom or hazard for more specific instructions.",
            ]
            call_rec = "ASSESS SCENE SAFETY; CALL EMERGENCY SERVICES IF NEEDED"
        else:
            steps = [
                "Ensure everyone nearby is in a safe, comfortable position.",
                "Monitor symptoms closely for any worsening such as trouble breathing, chest pain, severe pain, or dizziness.",
                "If you'd like specific first-aid steps, tell me the main symptom, injury, or hazard involved.",
            ]
            call_rec = "MONITOR CONDITION; SEEK MEDICAL ADVICE IF WORSENING"
        do_not_do = [
            "Do NOT ignore escalating symptoms or leave a distressed person alone.",
        ]
        emergency_numbers = ["112", "911", "108"]

    word_analysis, word_summary = analyze_words(clean_text)
    speech_segments = build_natural_speech_segments(
        tone_cat=tone_cat,
        category_title=category_title,
        urgency_level=urgency_level,
        tone_opening=tone_opening,
        steps=steps,
        do_not_do=do_not_do,
    )
    spoken_script = " ".join(seg["text"] for seg in speech_segments)

    summary_text = (
        f"{tone_opening}{category_title} ({urgency_level}, score {combined_score}/100). "
        f"Detected tone: {acoustics['toneLabel']}."
    )

    return {
        "engine": "local-acoustic-semantic",
        "transcript": clean_text,
        "wordAnalysis": word_analysis,
        "wordSummary": word_summary,
        "urgencyLevel": urgency_level,
        "urgencyBadge": urgency_badge,
        "urgencyScore": combined_score,
        "semanticScore": semantic_score,
        "acoustic": acoustics,
        "category": {
            "id": category_id,
            "title": category_title,
        },
        "callRecommendation": call_rec,
        "emergencyNumbers": emergency_numbers,
        "summary": summary_text,
        "toneAdaptiveOpening": tone_opening.strip(),
        "steps": steps,
        "doNotDo": do_not_do,
        "audioOutput": {
            "script": spoken_script,
            "segments": speech_segments,
            "tts": tts_profile,
        },
        "disclaimer": (
            "Guidance is for immediate support and informational triage only and does not replace "
            "professional medical, fire, or police emergency dispatch."
        ),
    }
