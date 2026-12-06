# Showcase: Pitch and Q&A Cheat Sheet

## Before people arrive

1. From `src/`, run `streamlit run app.py` and open the **Review queue** page.
2. Keep `Portrait_Matcher_Showcase.pptx` open in a second window, in slideshow mode, looping or on slide 1.
3. Delete `src/output/reviews.csv` (if it exists) so the queue starts at "0 of 82".

## 60-second pitch

> "The Brick Store Museum has over 1,300 studio portraits from around 1900, and they don't know who most of these people are. They do have about 300 photos where they know the name.
>
> We built a tool that finds every face, turns it into a 512-number face fingerprint with a pretrained ArcFace model, and ranks the named people who look most similar.
>
> We tested it on people the museum already knows: the right person comes first 77% of the time and is in the top five 86% of the time. Random guessing gets 0.6%.
>
> It doesn't just guess, though. If the best score is too low, it says 'no match found'. And the curator has the final say: here's the review queue. Is this Lillian Moody? Confirm. That face now joins the named gallery, so the tool gets better the more they use it."

## Demo path (2 minutes)

1. **Review queue:** show "Is this Lillian Moody?", point at the two full photos (same dress), then click **Confirm**. The sidebar counter goes up.
2. **Compare two photos:** it opens on Lillian Moody (identified) vs an unidentified portrait: "🟢 Likely the same person, 0.92". Switch photo B to any other photo to show "Probably different people". This is the professor's "is this the same person?" question, answered directly.
3. **Discoveries:** "Even before anyone reviewed anything, it found 4 'unidentified' photos that were already named, and 330 groups of the same unknown person."
4. **Browse collection → group photo:** choose `KFL3.27 Family Group with Albion Moody`. All 8 faces get labelled. "The file name says Albion Moody is in it. Our tool never reads file names, and it found him on its own as face 8."
5. **Upload a photo:** if a visitor has an old family photo on their phone, try it live. A "No match found" result is fine, because that's the honest answer.
6. **Results:** use this for anyone who asks about accuracy.

## Likely questions

| Question | Answer |
|---|---|
| How accurate is it? | 77% top-1 and 86% top-5 over 112 test searches; AUC 0.89 (0.92 on single portraits). |
| Did you train a model? | No. We used pretrained InsightFace models (SCRFD detector and ArcFace). There are too few labelled photos to train, and the pretrained features already separate people well. Our work is the pipeline, the evaluation, the thresholds and the curator tool. |
| How do you know a match isn't just chance? | We set the thresholds from the data. "Strong" (≥ 0.88) shows up by chance in only 1% of searches, and "Possible" (≥ 0.70) in 5%. Below that, the app says no match. |
| What if the person isn't in the collection? | Most unknown people won't be. That's why it says "No match found" instead of always guessing. |
| Where does it fail? | Group photos (missed 68% vs 17% for portraits), small faces (40% vs 15%) and big age gaps (similarity drops from 0.61 to 0.41 at 20+ years). |
| Why not use gender or age to filter? | We tried a gender filter and top-1 accuracy dropped from 77% to 64%, because the predicted gender is unreliable on old photos. |
| Can it handle group photos? | Yes. Every face is detected and matched at once, then labelled on the photo with a table of all faces. Small faces in group photos are harder, though (40% missed vs 15% for large faces). |
| Which tools did you use? | OpenCV for all the image work and restoration filters, the SCRFD face detector and ArcFace recognizer from InsightFace, ONNX Runtime to run them offline on a laptop, agglomerative clustering to group the same person, and Streamlit for the app. |
| Did you try cleaning up the old photos? | Yes, with OpenCV filters from class: histogram equalization, CLAHE and denoising. Denoise + CLAHE raised top-1 from 76.8% to 78.6% and denoising raised AUC from 0.89 to 0.90. That's only 2 more correct out of 112, and the most faded faces didn't improve. So it's a small gain, not a fix: ArcFace already handles contrast. |
| Why is 0.26 "likely same" when comparing but 0.88 needed when searching? | Comparing one pair: only 1% of different-person pairs score ≥ 0.26 (from our ROC). Searching 188 people: the best of 188 wrong people often scores high by luck, so we need ≥ 0.88 to keep chance hits at 1% of searches. |
| What's the clustering for? | It groups the same unknown person across photos (330 groups, 719 faces), so naming one face names the whole group. |
| Is the museum's data safe? | Everything runs offline on a laptop. No photo leaves the computer. |
| What would you do next? | A group photo solver (work out who is who in captioned group photos), photo restoration before matching, and family suggestions from the albums. |

## Key numbers

- 2,212 photos, 4,254 faces
- 1,354 unidentified, 324 identified, 534 family album photos
- Top-1 77%, top-5 86%, random 0.6%, AUC 0.89
- 8 strong and 78 possible suggestions for unknown faces
- 4 already identified, 4 new strong matches, 330 same-person groups
- Group photo vs portrait: 68% vs 17% missed; small vs large face: 40% vs 15%
- Age gap 0-4 vs 20+ years: similarity 0.61 vs 0.41
- Gender filter hurts: 76.8% to 64.3%; restoration helps a little: 76.8% to 78.6%
- Family albums: "possible" matches share the album surname 67% of the time vs 1.2% by chance
