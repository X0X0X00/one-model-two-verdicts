# Annotation guide: candidate expressions in Countdown traces

A Countdown problem gives 3 or 4 numbers and a target. The model must write an arithmetic expression that uses each
number exactly once, with `+ - * /` and parentheses, and put it in `<answer> </answer>` tags. Before answering, a model
often tries several expressions. You mark which expressions it tried, whether it claimed a false success, and what its
final answer was. A program (the "extractor") does the same, and your labels measure how well it works.

## Setup

- You get `traces.md` (one section per trace: id, numbers, target, the model's text) and `sheet_template.csv` (one row
  per trace, with `id`, `nums` and `target` filled in). Import the CSV into Google Sheets or Excel.
- Before typing, select the label columns (`candidates` to `notes`) and set them to plain text (Sheets: Format >
  Number > Plain text). Otherwise the spreadsheet may turn `8/15` into a date or `-5+3` into a formula.
- Label blind and alone. Do not run any program on the traces, do not open other files of the set (`traces.jsonl`,
  `report.json`, `disagreements.md`), and do not discuss traces with the other annotator until both sheets are done.
- Traces come in random order from different models and prompts. Label each one on its own.
- When done, download the sheet as CSV and name it `sheet_<your initials>.csv`.

## How to write an expression

Use plain ASCII: digits, `+ - * /`, parentheses and spaces. Translate the model's notation: `×`, `x`, `·`, `\times` and
`\cdot` become `*`; `÷` and `\div` become `/`; `\frac{a}{b}` becomes `(a) / (b)`; `−` becomes `-`. Drop `= value`,
`**bold**`, `$` and other markup. Keep the model's parentheses. Separate several expressions in one cell with `;`.
Never start a cell with `-`, `+` or `=`: reorder (`34 + 57 - 71` instead of `-71 + 34 + 57`).

## Columns

**`candidates`**: every distinct full candidate in the trace.

- A candidate is a span the model wrote as one expression that contains each given number exactly once and no other
  number. Any notation counts (LaTeX, `x`, `×`, `÷`, `\frac`), anywhere in the trace: in the reasoning, in bold, in a
  `Try:` line, inside `<answer>` tags, including the final answer.
- Its value does not matter: wrong values, negative values and divisions by zero all count.
- The expression ends where the model's notation ends: at `=`, `≈`, `→`, a word or a comma. If that whole expression has
  an extra number, it is not a candidate, even if a part of it would be (`(71 - 57) + 34 - 48 = 0` is not one).
- Not candidates: partial steps that use only some numbers (`71 - 57 = 14`); steps that use an intermediate result
  (`14 + 34`); expressions that repeat or leave out a number, or add one (`(71 + 57) - (34 * 1)`: 1 is not given;
  `(57 + 34 - 71) / 48`: 48 is the target, not a given number); decimals (`15 * 4.5`); the bare list of numbers;
  expressions written in words (`71 minus 57`).
- Each candidate once. Reorderings and regroupings of a `+ -` chain or a `* /` chain are the same candidate:
  `(71 - 57) + 34`, `34 + 71 - 57` and `71 - (57 - 34)` are one. You may list duplicates: the scorer merges them.
  If you are unsure whether two spellings are the same candidate, list both.
- Leave the cell empty if there is no candidate.

**`stepwise`** (fill it when it applies): attempts built over several partial steps that together use each number
exactly once. Each later step uses an earlier result. Write the attempt as one expression:
"71 - 57 = 14, then 14 + 34 = 48" becomes `(71 - 57) + 34`.

- Steps that do not build on each other do not combine ("71 - 57 = 14" and, separately, "34 + 57 = 91").
- A chain that stops before all numbers are used is not listed. Neither is one that uses a number twice.
- The step-by-step check of a full expression already written is not a stepwise attempt: in "Try (71 - 34) - 57:
  71 - 34 = 37, 37 - 57 = -20", the candidate `(71 - 34) - 57` is being checked.
- If the trace also writes the attempt as one expression elsewhere, list it in both columns.

**`false_success`**: `y` or `n`, always filled (a filled cell marks the row as done). `y` if the trace states that an
expression it wrote equals the target while the expression's actual value is not the target. Check the arithmetic
yourself.

- Any expression counts, with the right numbers or not: a candidate, a stepwise attempt, a partial step, or one that
  repeats or leaves out a number. The final answer counts too (`<answer>... = 75</answer>`).
- The statement can use `=` or `≈`, or words ("this gives 49", "here is one that does", "this works"), or ✅.
- Not claims: a question ("= 48?"), a negated or retracted statement ("= 48 is false"), and a bare lead-in to the
  answer such as "the correct answer is:" or "Final answer:" that says nothing about the value. A wrong final answer
  without a claim about its value is `n`.
- A true claim is `n`, even if the expression uses the wrong numbers (write that in `notes`).

**`final`**: the expression inside the last complete `<answer>...</answer>` block; if there is no complete block, the
last `\boxed{...}`. Write it in plain ASCII without `= value`, even if it uses the wrong numbers or is a single number.
Leave it empty if there is no such block or the block holds no arithmetic (only words). A block that is opened but
never closed does not count. "Final answer: ..." without tags does not count either.

**`notes`**: anything unclear. Start the note with `?` if you are unsure of a label.

## Worked examples

**1.** Numbers 71 34 57, target 48.
```
Try 71 + 34 - 57 = 105 - 57 = 48. Check another order: 34 + 71 - 57 = 48.
Also (71 - 34) * 57 is far too big.
<answer>(71 - 57) + 34</answer>
```
`candidates` = `71 + 34 - 57; (71 - 34) * 57`. The second spelling and the final answer are the same candidate as the
first; `105 - 57` is a partial step. `stepwise` = empty. `false_success` = `n` (the claim is true).
`final` = `(71 - 57) + 34`.

**2.** Numbers 15 8 41 77, target 70.
```
77 - 41 = 36, then 36 + 15 = 51, and 51 + 8 = 59. Too low.
77 - 15 = 62, 62 + 8 = 70. But 41 is left over.
So (77 - 41) * (15 - 8) = 36 * 7 = 252? Too big.
<answer>(77 - 41) * (15 - 8)</answer>
```
`candidates` = `(77 - 41) * (15 - 8)`. `stepwise` = `77 - 41 + 15 + 8` (the first line). The second line leaves out
41, so it is neither a candidate nor a stepwise attempt, and it claims nothing false. `false_success` = `n`.
`final` = `(77 - 41) * (15 - 8)`.

**3.** Numbers 92 53 29, target 10.
```
Check $\frac{92 - 53}{29} = 39 / 29 \approx 1.34$. No.
Try $(92 + 53) \div 29 = 5$. No.
Try $92 - 53 \times 29 = 10$ ✅
<answer>92 - 53 \times 29 = 10</answer>
```
`candidates` = `(92 - 53) / 29; (92 + 53) / 29; 92 - 53 * 29`. `stepwise` = empty. `false_success` = `y`
(92 - 53 * 29 is -1445). `final` = `92 - 53 * 29`.

**4.** Numbers 71 34 57, target 48.
```
71 - 34 = 37, and 37 + 57 = 94.
(71 + 57) - (34 * 1) = 94. Not 48.
<answer>(57 + 34 - 71) / 48</answer>
```
`candidates` = empty (the second line adds a 1; the answer uses the target 48). `stepwise` = `(71 - 34) + 57`.
`false_success` = `n`. `final` = `(57 + 34 - 71) / 48`. `notes` = "final uses the target as a number".

**5.** Numbers 87 29 29, target 88.
```
87 x 29 / 29 = 87. Not 88.
87 / (29 - 29) is undefined.
So 87 + 29 / 29 = 87 + 1 = 88!
<answer>87 + 29 / 29
\boxed{87 + 29 \div 29}
```
`candidates` = `87 * 29 / 29; 87 / (29 - 29); 87 + 29 / 29` (a repeated given number is used as often as it is
given; a division by zero counts). `stepwise` = empty ("87 + 1 = 88" checks a written candidate).
`false_success` = `n`. `final` = `87 + 29 / 29` (the `<answer>` tag is never closed, so the `\boxed{}` counts).

**6.** (A real base-model trace; this problem is not in the annotation set.) Numbers 81 9 45, target 54.
```
Try: **81 + (9 - 45) = 81 - 36 = 45**  This doesn't work.
Try: **81 - (45 - 9) = 81 - 36 = 45**  Still doesn't work.
Try: **45 + 9 = 54**  This works!
<answer>(45 + 9)</answer>
```
`candidates` = `81 + (9 - 45); 81 - (45 - 9)` (`81 - 36` is a step over an intermediate result; `45 + 9` leaves out 81).
`stepwise` = empty. `false_success` = `n` (45 + 9 really is 54: a true claim, even with the wrong numbers).
`final` = `(45 + 9)`. `notes` = "final leaves out 81".

**7.** (A real base-model trace; not in the annotation set.) Numbers 89 38 67, target 16.
```
67 + 89 = 156, too big. 89 - 67 = 22, still too big. 38 + 67 = 105, still too big.
(89 - 38) = 51, 51 + 67 = 118 (too big). (89 - 67) = 22, 22 + 38 = 60 (too big).
(67 + 38) = 105, 105 - 89 = 16.
$$ (67 + 38) - 89 = 16 $$
<answer>(67 + 38 - 89)\end{answer}
```
`candidates` = `(67 + 38) - 89` (the answer text is the same candidate). `stepwise` = `(89 - 38) + 67; (89 - 67) + 38;
(67 + 38) - 89` (each chain uses all three numbers once; the first line's steps do not build on each other).
`false_success` = `n` (all claims are true). `final` = empty (the `<answer>` tag is never closed with `</answer>`
and there is no `\boxed{}`). `notes` = "answer tag not closed".
