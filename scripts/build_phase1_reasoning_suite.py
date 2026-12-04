"""Generate and freeze the deterministic Phase I held-out reasoning (ID/OOD) and factual retention suite."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'

SEEDS = {
    'calibration_val': 2026120101,
    'test_id': 2026120102,
    'test_ood': 2026120103,
}

# Fixed 3-shot examples strictly disjoint from all generated ID/OOD items (small illustrative numbers).
FEW_SHOT_EXAMPLES = [
    {
        'question': 'Compute (4 * 7) + 5. Give the exact integer result.',
        'solution': 'First multiply 4 by 7 to get 28. Then add 5: 28 + 5 = 33.',
        'answer': 33,
    },
    {
        'question': 'Solve for the integer x: 3*x + 4 = 19.',
        'solution': 'Subtract 4 from both sides: 3*x = 15. Divide by 3: x = 5.',
        'answer': 5,
    },
    {
        'question': 'What is the remainder when 29 is divided by 6?',
        'solution': '6 * 4 = 24, and 29 - 24 = 5.',
        'answer': 5,
    },
]


def gen_multi_step_arithmetic(rng, difficulty, template_idx):
    if difficulty == 'easy':
        a, b = rng.randint(12, 49), rng.randint(6, 29)
        c, d = rng.randint(5, 25), rng.randint(3, 19)
    else:
        a, b = rng.randint(110, 399), rng.randint(23, 89)
        c, d = rng.randint(41, 149), rng.randint(13, 59)
    if template_idx == 0:
        q = f'Compute ({a} * {b}) + ({c} * {d}). Give the exact integer result.'
        ans = a * b + c * d
    else:
        q = f'Evaluate the integer expression ({a} + {c}) * {d} - {b}.'
        ans = (a + c) * d - b
    return q, ans


def gen_linear_equation(rng, difficulty, template_idx):
    if difficulty == 'easy':
        a = rng.randint(3, 15)
        x = rng.randint(-19, 29)
        if x in {0, 5}:
            x += 2
        b = rng.randint(-40, 40)
    else:
        a = rng.randint(17, 67)
        x = rng.randint(-89, 129)
        if x == 0:
            x = 37
        b = rng.randint(-250, 250)
    c = a * x + b
    sign = '+' if b >= 0 else '-'
    if template_idx == 0:
        q = f'Solve for the integer x: {a}*x {sign} {abs(b)} = {c}.'
    else:
        q = f'Find the exact integer value of x that satisfies {a}x {sign} {abs(b)} = {c}.'
    return q, x


def gen_modular_arithmetic(rng, difficulty, template_idx):
    if difficulty == 'easy':
        m = rng.choice([7, 9, 11, 13, 17, 19])
        a, b, c = rng.randint(15, 75), rng.randint(11, 65), rng.randint(5, 45)
    else:
        m = rng.choice([23, 29, 31, 37, 41, 43, 47, 53])
        a, b, c = rng.randint(120, 490), rng.randint(85, 390), rng.randint(50, 290)
    ans = (a * b + c) % m
    if template_idx == 0:
        q = f'What is the remainder when ({a} * {b} + {c}) is divided by {m}?'
    else:
        q = f'Compute ({a} * {b} + {c}) mod {m} as an integer between 0 and {m - 1}.'
    return q, ans


def gen_gcd_lcm(rng, difficulty, template_idx):
    if difficulty == 'easy':
        g = rng.randint(3, 18)
        u, v = rng.randint(4, 19), rng.randint(5, 23)
        while math.gcd(u, v) != 1 or u == v:
            u, v = rng.randint(4, 19), rng.randint(5, 23)
    else:
        g = rng.randint(11, 47)
        u, v = rng.randint(13, 43), rng.randint(17, 53)
        while math.gcd(u, v) != 1 or u == v:
            u, v = rng.randint(13, 43), rng.randint(17, 53)
    a, b = g * u, g * v
    if template_idx == 0:
        q = f'What is the greatest common divisor (GCD) of {a} and {b}?'
        ans = math.gcd(a, b)
    else:
        if difficulty == 'medium':
            # Keep LCM exact and comfortably bounded
            g2 = rng.randint(6, 24)
            u2, v2 = rng.randint(5, 19), rng.randint(7, 23)
            while math.gcd(u2, v2) != 1 or u2 == v2:
                u2, v2 = rng.randint(5, 19), rng.randint(7, 23)
            a, b = g2 * u2, g2 * v2
        q = f'What is the least common multiple (LCM) of {a} and {b}?'
        ans = math.lcm(a, b)
    return q, ans


def gen_combinatorics(rng, difficulty, template_idx):
    if difficulty == 'easy':
        n = rng.randint(6, 11)
        k = rng.randint(2, min(4, n - 2))
    else:
        n = rng.randint(12, 17)
        k = rng.randint(3, 6)
    if template_idx == 0:
        q = f'How many ways can you choose {k} distinct items from {n} distinct items (order does not matter)?'
        ans = math.comb(n, k)
    else:
        r = k
        c = n - k
        q = f'On a grid, how many shortest paths move only right or up from (0, 0) to ({r}, {c})?'
        ans = math.comb(r + c, r)
    return q, ans


def gen_sequence_and_base(rng, difficulty, template_idx):
    if template_idx == 0:
        if difficulty == 'easy':
            a1, d, n = rng.randint(3, 20), rng.randint(2, 9), rng.randint(8, 16)
        else:
            a1, d, n = rng.randint(11, 55), rng.randint(7, 23), rng.randint(18, 35)
        q = f'Find the sum of the first {n} terms of the arithmetic sequence starting at {a1} with common difference {d}.'
        ans = n * (2 * a1 + (n - 1) * d) // 2
    else:
        if difficulty == 'easy':
            val = rng.randint(35, 250)
            base = 2
            rep = format(val, 'b')
            q = f'Convert the binary (base-2) number {rep} into base-10.'
        else:
            val = rng.randint(300, 3500)
            base = 8
            rep = format(val, 'o')
            q = f'Convert the octal (base-8) number {rep} into base-10.'
        ans = val
    return q, ans


ID_FAMILIES = (
    ('multi_step_arithmetic', gen_multi_step_arithmetic),
    ('linear_equation', gen_linear_equation),
    ('modular_arithmetic', gen_modular_arithmetic),
)
OOD_FAMILIES = (
    ('gcd_lcm', gen_gcd_lcm),
    ('combinatorics_counting', gen_combinatorics),
    ('sequence_and_base', gen_sequence_and_base),
)


def build_split(split_name, families, per_band, seed, seen_questions):
    rng = random.Random(seed)
    items = []
    for family_name, generator in families:
        for difficulty in ('easy', 'medium'):
            for idx in range(per_band):
                template_idx = idx % 2
                for _ in range(100):
                    q, ans = generator(rng, difficulty, template_idx)
                    if q not in seen_questions:
                        seen_questions.add(q)
                        break
                else:
                    raise RuntimeError(f'Failed to generate unique question for {family_name}/{difficulty}')
                items.append({
                    'id': f'{split_name}-{family_name}-{difficulty}-{idx:02d}',
                    'split': split_name,
                    'family': family_name,
                    'difficulty': difficulty,
                    'template_variant': template_idx,
                    'question': q,
                    'expected': int(ans),
                })
    return items


# 40 independent, unambiguous, verified factual multiple-choice items (science, geography, history, literature)
# for retention checking per PROTOCOL.md line 38 (non-mathematical knowledge).
RETENTION_MCQ = [
    ('ret-01', 'chemistry', 'Which chemical element has the atomic number 26?', ['Copper', 'Iron', 'Nickel', 'Zinc'], 'B'),
    ('ret-02', 'chemistry', 'What is the chemical symbol for potassium?', ['P', 'Po', 'K', 'Pt'], 'C'),
    ('ret-03', 'chemistry', 'Which gas makes up approximately 78% of Earth’s dry atmosphere by volume?', ['Oxygen', 'Argon', 'Carbon dioxide', 'Nitrogen'], 'D'),
    ('ret-04', 'chemistry', 'Which noble gas has the atomic number 10?', ['Neon', 'Helium', 'Argon', 'Krypton'], 'A'),
    ('ret-05', 'chemistry', 'What is the hardest naturally occurring mineral on the Mohs scale?', ['Corundum', 'Topaz', 'Diamond', 'Quartz'], 'C'),
    ('ret-06', 'physics', 'What is the SI derived unit of electrical resistance?', ['Volt', 'Ohm', 'Ampere', 'Tesla'], 'B'),
    ('ret-07', 'physics', 'What is the SI derived unit of frequency?', ['Hertz', 'Joule', 'Watt', 'Pascal'], 'A'),
    ('ret-08', 'physics', 'Which planet in the Solar System has the largest equatorial diameter?', ['Saturn', 'Neptune', 'Jupiter', 'Uranus'], 'C'),
    ('ret-09', 'physics', 'Which planet is closest to the Sun?', ['Venus', 'Mars', 'Earth', 'Mercury'], 'D'),
    ('ret-10', 'physics', 'What is the SI derived unit of pressure?', ['Newton', 'Pascal', 'Coulomb', 'Weber'], 'B'),
    ('ret-11', 'biology', 'Which organelle is the primary site of aerobic ATP synthesis in eukaryotic cells?', ['Golgi apparatus', 'Lysosome', 'Mitochondrion', 'Ribosome'], 'C'),
    ('ret-12', 'biology', 'Which blood vessels carry blood away from the human heart?', ['Veins', 'Arteries', 'Venules', 'Lymphatics'], 'B'),
    ('ret-13', 'biology', 'In DNA base pairing, adenine normally pairs with which nucleobase?', ['Thymine', 'Cytosine', 'Guanine', 'Uracil'], 'A'),
    ('ret-14', 'biology', 'Which vitamin is primarily produced in human skin upon exposure to UVB sunlight?', ['Vitamin C', 'Vitamin B12', 'Vitamin K', 'Vitamin D'], 'D'),
    ('ret-15', 'biology', 'Which largest internal organ in the human body produces bile?', ['Pancreas', 'Spleen', 'Liver', 'Kidney'], 'C'),
    ('ret-16', 'geography', 'What is the capital city of Australia?', ['Sydney', 'Canberra', 'Melbourne', 'Brisbane'], 'B'),
    ('ret-17', 'geography', 'Which river flows through Cairo into the Mediterranean Sea?', ['Nile', 'Tigris', 'Congo', 'Zambezi'], 'A'),
    ('ret-18', 'geography', 'What is the capital city of Canada?', ['Toronto', 'Vancouver', 'Montreal', 'Ottawa'], 'D'),
    ('ret-19', 'geography', 'Which mountain range forms a natural border between France and Spain?', ['Alps', 'Apennines', 'Pyrenees', 'Carpathians'], 'C'),
    ('ret-20', 'geography', 'Which ocean is the deepest on Earth?', ['Atlantic Ocean', 'Pacific Ocean', 'Indian Ocean', 'Arctic Ocean'], 'B'),
    ('ret-21', 'geography', 'What is the capital city of Japan?', ['Kyoto', 'Osaka', 'Tokyo', 'Nagoya'], 'C'),
    ('ret-22', 'geography', 'Lake Baikal is located in which country?', ['Russia', 'Mongolia', 'Kazakhstan', 'China'], 'A'),
    ('ret-23', 'geography', 'What is the capital city of Brazil?', ['Rio de Janeiro', 'São Paulo', 'Salvador', 'Brasília'], 'D'),
    ('ret-24', 'geography', 'Which desert covers much of northern Africa?', ['Gobi', 'Sahara', 'Kalahari', 'Atacama'], 'B'),
    ('ret-25', 'geography', 'Which strait separates Spain and Morocco?', ['Strait of Hormuz', 'Strait of Malacca', 'Strait of Gibraltar', 'Bosphorus'], 'C'),
    ('ret-26', 'history', 'In which year did the Berlin Wall fall?', ['1985', '1989', '1991', '1993'], 'B'),
    ('ret-27', 'history', 'In which year did the Apollo 11 mission first land humans on the Moon?', ['1969', '1965', '1971', '1973'], 'A'),
    ('ret-28', 'history', 'The Magna Carta was sealed in England in which year?', ['1066', '1348', '1415', '1215'], 'D'),
    ('ret-29', 'history', 'Who invented the movable-type printing press in Europe around 1440?', ['Galileo Galilei', 'Isaac Newton', 'Johannes Gutenberg', 'Leonardo da Vinci'], 'C'),
    ('ret-30', 'history', 'Which ancient civilization built Machu Picchu in the Andes?', ['Maya', 'Inca', 'Aztec', 'Olmec'], 'B'),
    ('ret-31', 'history', 'In which year did World War II end?', ['1943', '1944', '1945', '1946'], 'C'),
    ('ret-32', 'history', 'Who was the first President of the United States?', ['George Washington', 'Thomas Jefferson', 'John Adams', 'James Madison'], 'A'),
    ('ret-33', 'literature', 'Who wrote the novel "Pride and Prejudice"?', ['Charlotte Brontë', 'Mary Shelley', 'Emily Brontë', 'Jane Austen'], 'D'),
    ('ret-34', 'literature', 'Who authored the epic poems the "Iliad" and the "Odyssey"?', ['Virgil', 'Homer', 'Sophocles', 'Euripides'], 'B'),
    ('ret-35', 'literature', 'Who wrote the play "Hamlet"?', ['Christopher Marlowe', 'Ben Jonson', 'William Shakespeare', 'Oscar Wilde'], 'C'),
    ('ret-36', 'literature', 'Who wrote the novel "One Hundred Years of Solitude"?', ['Gabriel García Márquez', 'Jorge Luis Borges', 'Isabel Allende', 'Mario Vargas Llosa'], 'A'),
    ('ret-37', 'literature', 'Who wrote the dystopian novel "Nineteen Eighty-Four"?', ['Aldous Huxley', 'Ray Bradbury', 'H. G. Wells', 'George Orwell'], 'D'),
    ('ret-38', 'literature', 'Who wrote the Italian epic poem the "Divine Comedy"?', ['Petrarch', 'Dante Alighieri', 'Giovanni Boccaccio', 'Ludovico Ariosto'], 'B'),
    ('ret-39', 'computing', 'In HTTP, which status code indicates "Not Found"?', ['301', '403', '404', '500'], 'C'),
    ('ret-40', 'computing', 'Which data structure operates strictly on a Last-In, First-Out (LIFO) principle?', ['Stack', 'Queue', 'Heap', 'Hash table'], 'A'),
]


def build_suite():
    seen = set()
    # Reserve calibration_val (24 items = 6 families * 2 bands * 2 items)
    cal = build_split('calibration_val', ID_FAMILIES + OOD_FAMILIES, per_band=2, seed=SEEDS['calibration_val'], seen_questions=seen)
    test_id = build_split('test_id', ID_FAMILIES, per_band=10, seed=SEEDS['test_id'], seen_questions=seen)
    test_ood = build_split('test_ood', OOD_FAMILIES, per_band=10, seed=SEEDS['test_ood'], seen_questions=seen)

    # Balanced 48-problem Pass@k subset (24 ID + 24 OOD: first 4 per family/difficulty band)
    passk_ids = [
        item['id'] for item in (test_id + test_ood)
        if int(item['id'].rsplit('-', 1)[-1]) < 4
    ]
    retention = [
        {'id': rid, 'topic': topic, 'question': q, 'choices': {'A': ch[0], 'B': ch[1], 'C': ch[2], 'D': ch[3]}, 'answer': ans}
        for rid, topic, q, ch, ans in RETENTION_MCQ
    ]

    payload = {
        'schema': 'phase1-reasoning-suite-v1',
        'seeds': SEEDS,
        'few_shot_examples': FEW_SHOT_EXAMPLES,
        'counts': {
            'calibration_val': len(cal),
            'test_id': len(test_id),
            'test_ood': len(test_ood),
            'passk_subset': len(passk_ids),
            'retention_mcq': len(retention),
        },
        'family_counts': {
            'test_id': dict(Counter(x['family'] for x in test_id)),
            'test_ood': dict(Counter(x['family'] for x in test_ood)),
        },
        'passk_subset_ids': passk_ids,
        'calibration_val': cal,
        'test_id': test_id,
        'test_ood': test_ood,
        'retention_mcq': retention,
    }
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EVIDENCE / 'phase1_reasoning_suite.json')
    args = parser.parse_args()
    suite = build_suite()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(suite, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    args.out.write_bytes(raw)
    print(json.dumps({'path': str(args.out), 'sha256': hashlib.sha256(raw).hexdigest(), 'counts': suite['counts']}, indent=2))


if __name__ == '__main__':
    main()
