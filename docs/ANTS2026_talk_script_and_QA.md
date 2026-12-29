# ANTS 2026 talk: slides, script and Q&A

**Talk:** Fri 18 Dec, 5:15 to 5:30 PM, Track C, session C2, IIT Roorkee. About 11 and a half minutes of talk, the rest for questions.

**Deck:** `docs/Generative Semantic Communication Under Noise Using Transformers.pptx`, 12 visible slides plus hidden backups 13 and 14. This script matches that file as it is now. The copy `ANTS2026-talk-with-notes.pptx` (Table I chart on slide 7, Fig. 2 on hidden slide 15) is not in this repo. If you present from that copy instead, use the "Table I chart" lines marked on slide 7 and the slide 15 note at the end of the script.

**How to read this:** each slide has its timing and who says what. **Bold** is what to stress out loud. You two alternate inside slides, not by halves.

---

## Before you go on stage: 5 things to settle with Aggam

1. **Slide 7: which chart.** Fig. 2 doesn't match Table I. At 10 dB the figure shows cosine about 0.65 and success about 0.26, while Table I says 0.71 and 60% collapse. Its success curve also climbs back to about 0.35 at 0 dB, while Table I says 100% collapse.
   - The current deck keeps Fig. 2 on slide 7. Its bullets now read the figure's own numbers, and its caption names the data: 10,000 sentences for cosine, 1,000 for decoding, 2 dB steps.
   - Slides 4 and 10 still quote Table I (0.71 and 60%).
   - Pick one version and agree the answer to question 29.
2. **Sample size.** From the notebook (`src/semantic_embeddings_T5small.ipynb`):
   - Table I's cosine and collapse at 20, 15 and 10 dB come from a **15-sentence diagnostic subset** (1/15, 3/15 and 9/15 collapsed).
   - Fig. 2 uses **10,000 sentences for cosine and 1,000 for decoding**.
   - BLEU, ROUGE-L and BERTScore use **1,000 sentences**.
   - Each sentence gets **one channel draw per SNR**.
   - **The 5 dB and 0 dB rows of Table I are not in the notebook.** Find where they came from before someone asks.
   - Question 28 needs all of this.
3. **Clean-channel answer.** Your later rerun found many near-empty outputs with no channel at all.
   - Agree the wording in question 7 so you both say the same thing.
   - Slide 8's first bullet already mentions this ("partly near-empty outputs the model gives even with no channel"). If you'd rather not raise it unprompted, change that bullet to "BLEU is low at every SNR, so read its drop, not its level".
4. **Length breakdown.** Done: slide 9 now shows the 11 dB numbers. They come from the notebook's length sweep, 30 sentences per bucket.
5. **Paper vs. code.** Know these before the Q&A:
   - **Token limit:** the paper says outputs are cut at N = 50 tokens. The notebook calls `generate` with `max_length=60`.
   - **Collapse rule:** the rule in the code has no length check. An output counts as collapsed if it is under 5 characters, under 30% letters, or over 70% repeated words. The 11 dB length test adds a repeated-phrase check.
   - **Prefix:** the "paraphrase:" prefix is only used in the BLEU/ROUGE-L/BERTScore run. It is not used in the Table I or Fig. 2 runs.
   - Don't raise these yourselves, but don't contradict the code if asked (questions 9 and 22).

---

## What the current deck says (changes that close off likely questions)

- **Slide 7:** Fig. 2 stays.
  - The bullets read the figure: cosine about 0.94 to about 0.65 and success about 0.88 to about 0.26, from 20 to 10 dB. Below 10 dB success stays under about 0.35.
  - The caption names the data behind it.
- **Slide 8:**
  - The caption says the scores are averages and only the generated outputs come from one example sentence.
  - The first bullet no longer blames low BLEU on paraphrasing alone.
  - The BERTScore header no longer wraps.
- **Slide 9:**
  - "Each collapsed output never emits an end token" became "Outputs that loop never emit an end token", since gibberish outputs can stop early.
  - The 11 dB length result now has numbers: 0.43 to 0.63 in every bucket, mean 0.49.
- **Slide 10:** "Collapse rises sharply below 10 dB" became "Collapse jumps from 20% to 60% between 15 and 10 dB", which is where Table I shows the jump.
- **Hidden slides 13 and 14:** the equations are native PowerPoint equations.

---

## Who owns what in Q&A

- **Jai:** channel, quantization, MMSE, bandwidth, design implications, MiniLM control and fallback. Backup slide 13.
- **Aggam:** T5, cross-attention, decoding, collapse rule, BLEU, ROUGE-L, BERTScore, Fig. 2. Backup slide 14.
- Whoever owns it answers in two sentences and stops. The other adds a line only if a number is missing.
- To jump to a hidden slide in slide show, type its number and press Enter.

---

## Slide-by-slide script

### Slide 1 · Title (0:00 to 0:30)

**Jai:** Good evening everyone. I'm Jai, and this is Aggam. We're from SRM, and this work is with Navneet Nayan, and Dr. Radhika Gour and Dr. Suneel Yadav from IIIT Allahabad.

**Aggam:** Our paper puts T5 on both ends of a noisy wireless link and looks at **what the decoder actually writes** when the channel gets bad.

### Slide 2 · Contents (0:30 to 0:45)

**Aggam:** We'll go through the background, the gap we found, our setup, the results, and what we think should change.

> One line only. Don't read the list.

### Slide 3 · Introduction (0:45 to 1:45)

**Jai:** Classical links try to get every bit across. Semantic communication only needs **the meaning to survive**, and DeepSC showed that can be learned end to end for text. It's often pitched as a building block for 6G, where bandwidth is tight.

**Aggam:** In the generative version, a transformer encoder turns the sentence into hidden states, and a decoder rebuilds it token by token. So the receiver doesn't need a stored list of sentences. The catch is that **each word depends on the words before it**.

**Jai:** In this work we put T5-small over Rayleigh fading with AWGN, and checked what the decoder writes as the SNR drops.

### Slide 4 · Motivation and Related Work (1:45 to 3:00)

**Aggam:** Earlier work, DeepSC, the robust text links and Mem-DeepSC, shows semantic links work, even at low SNR. But generative links are mostly judged by BERT cosine similarity, and that's computed on the hidden states **before any text is written**.

**Jai:** A generative decoder feeds on its own earlier outputs, and very little work looks at what it writes when its input is noisy. So we decoded every received sentence and scored the text itself.

**Jai:** Here's why that matters. At 10 dB, cosine similarity is **0.71**. Most people would call that fine. At the same SNR, **60 percent of the outputs collapse**.

> Pause after 60 percent.

### Slide 5 · System Model (3:00 to 4:15)

**Jai:** The T5-small encoder output is our payload, 512 values per token. We quantize each value to 8 bits, map the bits to BPSK and send them over Rayleigh fading with AWGN. There's **no channel coding, on purpose**. Coding would shift where things break, not what the decoder does once errors get through.

**Aggam:** At the receiver, an MMSE equalizer undoes the fading. We dequantize and get the noisy states, H-hat. These go straight into the T5 decoder's cross-attention, and it writes the sentence greedily, one token at a time. We used **pretrained T5-small as it is, with no noise training**, because we wanted to see how a standard decoder behaves.

> Details are on hidden slides 13 and 14 if someone asks.

### Slide 6 · Experimental Setup (4:15 to 5:15)

**Jai:** We used 10,000 English Wikipedia sentences, 4 to 64 characters long. Every input gets the prefix "paraphrase:", so the decoder has one fixed task. SNR goes from 20 down to 0 dB in 5 dB steps. As a control, a MiniLM retrieval link runs over the same channel and picks the closest sentence from a list instead of generating one.

**Aggam:** We track two things. Cosine similarity between the sent and received hidden states, which is what most papers report. And **collapse probability**: an output counts as collapsed if it loops or isn't a sentence at all. On top of that, BLEU, ROUGE-L and BERTScore for output quality.

> The slide says "loops to the 50-token limit". Out loud, "loops" is enough (see point 5 above).

### Slide 7 · Results: cosine vs. collapse (5:15 to 6:45)

**Current deck (Fig. 2):**

**Aggam:** This is the main result. Blue is cosine similarity over 10,000 sentences, red is how often decoding succeeds over 1,000. Cosine falls a little at a time: about **0.94 at 20 dB, about 0.65 at 10**.

**Jai:** Success doesn't. It goes from about 0.88 at 20 dB to about **0.26 at 10 dB**, and stays low below that.

**Jai:** Judged on cosine alone, this link seems to degrade gracefully. It doesn't. At 10 dB cosine still reads about 0.65, yet **about three in four outputs collapse**.

> Read numbers from the slide text, never off the figure.

**If you use the Table I chart instead:**

**Aggam:** Blue is cosine similarity, red is collapse probability, both from Table I. Cosine falls a little at a time: 0.96 at 20 dB, 0.71 at 10, 0.32 at 0.

**Jai:** Collapse doesn't. 7 percent at 20 dB, 20 at 15, then **60 percent at 10 dB**. By 0 dB every output has collapsed. Judged on cosine alone, this link seems to degrade gracefully. It doesn't.

### Slide 8 · Results: Table I (6:45 to 8:15)

**Jai:** These are real outputs for one example sentence, with the averaged scores next to them. At 20 dB you get a synonym swap, progress for advancement. At 15 dB the meaning drifts: artificial intelligence becomes artificial networks.

**Jai:** At 10 dB it gets **stuck repeating "the"**. Below that it's just punctuation.

**Aggam:** The scores agree. From 15 to 10 dB, **BLEU drops by over 78 percent and ROUGE-L by 79**. BLEU is low at every SNR, so we read its drop, not its level. BERTScore stays near 0.86 at high SNR and falls in the same order. **Every metric drops at the same place**, so the collapse is real, not a quirk of one metric.

> Don't say BLEU is low because T5 paraphrases. See question 7.

### Slide 9 · Results: why the decoder collapses (8:15 to 9:45)

**Aggam:** Why does a 0.71 vector give garbage? The noise in H-hat goes straight into the keys and values. **Softmax is exponential**, so a small shift pushes Q K-transpose outside anything the model saw in training, and attention lands in the wrong place.

**Jai:** The decoder picks a wrong token, and **that token becomes the next query**. It's the exposure bias problem from NLP. In training it always saw correct previous words. Here it sees its own mistakes, and it doesn't recover.

**Aggam:** Length helps only at 15 dB, where longer sentences hold together, though T5 fills the gaps from its pretraining. At 11 dB, collapse is **between 43 and 63 percent in every length bucket**, from 5 to over 30 tokens.

**Jai:** And a looping output never emits an end token, so it runs all the way to the token limit. **The worst outputs cost the most.**

### Slide 10 · Conclusion and Future Works (9:45 to 11:00)

**Jai:** So, to sum up. At 10 dB, cosine is 0.71 while 60 percent of outputs collapse, and the jump happens **between 15 and 10 dB**. The failure starts in cross-attention and the autoregressive loop amplifies it. **Report what the decoder writes alongside cosine.** BERTScore was the most reliable quality metric we had. For now, generative links suit high-SNR backhaul more than edge IoT or URLLC.

**Aggam:** For future work, the simplest fix is a **hybrid receiver that falls back to MiniLM retrieval below 15 dB**, since retrieval doesn't generate, so it can't loop. Then attention that penalizes out-of-place keys, noise-aware training, memory as in Mem-DeepSC, and channel coding to push the threshold lower.

### Slide 11 · References (11:00 to 11:05)

**Aggam:** The full references are in the paper.

> Don't stop on this slide.

### Slide 12 · Thank You (11:05 to 11:30)

**Jai:** Thank you for listening. The QR on the left is the paper, and the one on the right is the code and data. This work was supported by DoT and TCOE under the TTDF scheme.

**Aggam:** We're happy to take questions.

### Slide 13 · Backup: Transmitter and Channel (hidden, Q&A only)

**Jai:** Use for questions on quantization, BPSK, MMSE or channel coding. Answer in two sentences, then go back.

> In slide show, type 13 then Enter to jump here.

### Slide 14 · Backup: Receiver and Decoding (hidden, Q&A only)

**Aggam:** Use for questions on greedy decoding, the token limit, or encoder_outputs versus inputs_embeds.

> In slide show, type 14 then Enter to jump here.

### Slide 15 · Backup: Fig. 2 (only in the ANTS2026-talk-with-notes copy)

**Aggam:** Only if someone asks about Fig. 2 in the paper. Use the agreed answer to question 29, then go back to Table I.

---

## Cutting to 10 minutes if the chair is short on time

Skip slide 2, keep only Jai's first and last lines on slide 3, and drop the length lines on slide 9. **Never cut slides 4, 7, 8 or 10.**

---

## Q&A defense sheet

**Rules:** two sentences, then stop. Don't volunteer new numbers. "We didn't test that, it's in our follow-up" is a full answer. Don't argue, don't apologize. If you don't know, say what the paper shows and stop there.

★ marks the 5 most likely questions.

### A. The core claim

**1. Cosine also drops with SNR. Why do you say it hides the failure?** *(Aggam)*
It drops smoothly, 0.87 to 0.71, while collapse triples from 20 to 60 percent. A value of 0.71 doesn't tell you most sentences are broken.
*If pushed:* in a later per-sentence check on 500 sentences, cosine of the hidden states told usable and collapsed outputs apart no better than chance (about 0.5), while BERTScore did it well (about 0.9).

**2. Why not compare against DeepSC or other SemCom systems?** *(Jai)*
We're not proposing a better system. The question is whether the usual metric can be trusted for a generative receiver, so the comparison that matters is cosine against behaviour on the same link.

**3. Exposure bias is already known. What's new?** *(Aggam)*
It's known in NLP. What's new is showing the channel triggers it in a SemCom receiver, and that the embedding metrics people use don't see it.

**4. You say collapse is inversely proportional to SNR. Linearly?** *(Aggam)*
No, we mean they move in opposite directions. The actual shape is a cliff, which is the point.

### B. Model choices

**5. ★ Was T5 fine-tuned? Would training with noise fix this?** *(Aggam)*
No, we used pretrained T5-small with no noise training, on purpose, to see how a standard decoder behaves. Noise-aware training will probably move the cliff, and it's our next step, but we haven't measured it, so we don't claim it.

**6. Why T5-small and not GPT, BART or a bigger model?** *(Aggam)*
T5's encoder and decoder split cleanly into transmitter and receiver, and a decoder-only model has no separate encoder to send. Small enough to be plausible at the edge. We haven't tested larger models.

**7. ★ Why is BLEU only 18.79 even at 20 dB? What does the clean channel give?** *(Aggam, Jai adds the last line only if pushed)*
Two reasons. The decoder rewords, which BLEU punishes. And pretrained T5-small was never trained on a "paraphrase:" task, so even without noise some outputs are short or off task. That part is the model, not the channel, which is why we read the change across SNR, not the absolute BLEU.
- *If pushed on the clean row of the slide 8 table:* that row is one example sentence. Our collapse rule counts loops, gibberish and outputs under 5 characters, but not short real answers. When we reran it later with a no-channel control, a large share of greedy outputs were near-empty even with no noise. That doesn't touch the main result, because the drop from 15 to 10 dB is the channel, but we agree a no-channel control should be reported, and it's in our follow-up.
- *If asked "how many":* about half with greedy decoding, about a third with beam search. Don't give more detail than that.
- *Note for you two:* the paper explains low BLEU at high SNR as paraphrasing, and your survey draft already corrects that. This answer is the honest middle: it doesn't claim the paper is wrong about the cliff, because it isn't.

**8. Why greedy decoding? Beam search would fix it.** *(Aggam)*
Greedy is deterministic, so any change comes from the channel. We checked beam search afterwards: it helps at 15 to 20 dB, but at 10 dB most outputs still collapse, and below 8 dB it makes no difference.

**9. Why the "paraphrase:" prefix?** *(Aggam)*
T5 is text-to-text and needs a task prefix. One fixed prefix keeps the task the same for every sentence and every SNR.
*Know this:* in the notebook, the prefix is used in the BLEU/ROUGE-L/BERTScore run, not in the Table I or Fig. 2 runs. Don't claim more than "the quality metrics use one fixed prefix" if pressed.

**10. Why did inputs_embeds fail?** *(Jai)*
inputs_embeds is the encoder's input, so the states get run through the encoder a second time, which they were never meant for. encoder_outputs hands them straight to cross-attention, which is where a receiver should take them.

**11. Equation 8 drops the position bias P. Why?** *(Aggam)*
P is computed at the receiver from token positions. It's never sent over the channel, so noise can't touch it. The damage comes only from the noisy keys and values.

### C. Channel and physical layer

**12. ★ Why no channel coding? Isn't an uncoded link unrealistic?** *(Jai)*
Real systems will use LDPC or polar codes, and that pushes the cliff to a lower SNR. It doesn't remove it: once residual errors reach the decoder, the same softmax and feedback effect kicks in. We wanted the raw decoder behaviour, so we kept the link uncoded.

**13. ★ You send 512 values per token. What's the bandwidth cost compared to sending text?** *(Jai)*
Yes, it's far more than sending the text: 4,096 bits per token at 8 bits per value. This paper doesn't claim bandwidth efficiency, it studies how the decoder behaves under noise. Compressing the payload is separate work.
*If pushed:* we measured it in follow-up work, and right now this link costs much more than compressed, coded text at the same quality. We say that openly there.

**14. Why BPSK?** *(Jai)*
One bit per symbol gives a clean map from SNR to bit errors. Higher-order QAM has more errors at the same SNR, so the cliff would just move up.

**15. Why Rayleigh?** *(Jai)*
It's the standard flat-fading model with no line of sight, a hard but common case. Rician or frequency-selective channels are future work.

**16. Is channel knowledge perfect?** *(Jai)*
Yes, the receiver knows h exactly in Equation 5. Estimation error would only make things worse, so our numbers are on the kind side.

**17. Why MMSE and not zero forcing?** *(Jai)*
Zero forcing divides by h, so in a deep fade it blows up the noise. MMSE adds sigma squared to the denominator, which caps that.

**18. How does the receiver know H min and H max? Isn't that batch-dependent?** *(Jai)*
They're two numbers per batch, assumed sent without error as side information, so the overhead is tiny. Yes, scaling depends on the batch, and fixed bounds are the cleaner choice. It's on our list.

**19. Why 8 bits?** *(Jai)*
Quantization alone doesn't hurt: with no channel noise, cosine stays at 1.00. So every loss you see comes from the channel.

**20. What bit error rate does each SNR give?** *(Jai)*
Standard formula for uncoded BPSK over Rayleigh, not measured in the paper: about 0.25% at 20 dB, 0.8% at 15, 2.3% at 10, 6.4% at 5 and 15% at 0 dB. At 10 dB about 17% of the 8-bit values have at least one flipped bit, and a flip in the top bit moves a value by half its range. That's why cosine still looks decent while some values are badly wrong.

**21. Why 5 dB steps and why stop at 0 dB?** *(Jai)*
That covers a good link down to cell edge. By 0 dB almost every output has collapsed, so going lower shows nothing new.

### D. Metrics

**22. How exactly do you decide an output has collapsed? Is the rule validated?** *(Aggam)*
It's an automatic rule. An output collapses if it's near-empty (under 5 characters), mostly symbols (under 30% letters), or repetitive (over 70% repeated words), and looping outputs are caught by the repetition check. We haven't checked it against human ratings yet.

**23. Why token-level cosine?** *(Aggam)*
It's the standard in the literature, and it measures exactly what reaches the decoder. That's the thing we wanted to test.

**24. BERTScore gives 0.77 to "... ... ...". How is that reliable?** *(Aggam)*
Raw BERTScore has a high floor, because even unrelated text scores around 0.7 to 0.8. What matters is that it falls in the right order, and per sentence it separates good from broken outputs well. Rescaled BERTScore would widen the range.

**25. Why both BLEU and ROUGE-L?** *(Aggam)*
BLEU checks n-gram precision and ROUGE-L checks the longest common word sequence. They're different lexical measures, and they drop together, so the cliff isn't one metric's quirk.

**26. BLEU is about overlap. Isn't BERTScore enough?** *(Aggam)*
BERTScore alone misses exact wording, BLEU alone punishes good rewording. We report both because they fail in different ways.

### E. Results and figures

**27. ★ Slide 6 lists a MiniLM control. Where are its results?** *(Jai)*
It's there as a reference for a link that retrieves instead of generating, on the same channel. We kept this paper on the decoder, so its numbers aren't in it. In our runs, when the sentence is in its database, it returns the right one over 99 percent of the time, even at 0 dB. Its limit is that it can only return sentences it has stored.
*Why 15 and not 10 dB:* collapse is already 20 percent at 15 dB, so switching there leaves margin before the cliff.

**28. How many sentences per SNR? Any error bars?** *(Aggam)*
Fig. 2 is 10,000 sentences for cosine and 1,000 for decoding, and the quality metrics are 1,000 sentences, each with one channel draw per SNR. We didn't plot confidence intervals, but at 1,000 sentences the uncertainty is small next to the size of the drop.
- *For scale:* with 1,000 sentences around 60 to 75 percent collapse, one standard error is about 1.5 points.
- **Careful:** Table I's 20, 15 and 10 dB collapse values come from a 15-sentence diagnostic subset, where one standard error is about 13 points. Don't claim the 1,000-sentence error bar for Table I.
- Confirm the source of the 5 and 0 dB rows before the talk.

**29. Fig. 2 doesn't match Table I, and its success goes up below 8 dB. Why?** *(Aggam)*
Fig. 2 is a separate, larger run: 10,000 sentences for cosine, 1,000 for decoding, in 2 dB steps. Table I's 20 to 10 dB numbers come from a smaller diagnostic subset, so the numbers sit apart, but both show the same thing: cosine falls slowly while decoding fails much faster.
- *If asked about the rise below 8 dB:* success stays under about 0.35 all the way down. The rise most likely comes from how the automatic rule classifies very noisy outputs, not from the receiver recovering.
- *Notes for you two:*
  - Both runs use the same collapse rule in the notebook, so don't say the rules differ.
  - Check a few 0 dB outputs that were marked as not collapsed before you give the "rule" explanation.

**30. Where's the data for the length result at 11 dB?** *(Aggam)*
It's on slide 9: collapse between 0.43 and 0.63 in each length bucket (5 to 10, 11 to 15, 16 to 20, 21 to 25, 26 to 30 and 31+ tokens), mean 0.49, from 30 sentences per bucket. The paper gives it in text for space.

**31. 60 percent fail at 10 dB. Couldn't a smarter stopping rule save it?** *(Aggam)*
A stopping rule saves compute but not the sentence. That's why we suggest a retrieval fallback instead of trying harder with generation.

### F. Implications

**32. Is this specific to T5?** *(Aggam)*
The mechanism, softmax attention plus feeding outputs back in, is common to transformer decoders. But we only tested T5-small, so we don't claim more than that.

**33. Why do you say compute is wasted?** *(Jai)*
Generation runs N sequential passes, and a looping output never emits an end token, so it runs all the way to the token limit. The worst outputs cost the most.

**34. What's next?** *(Jai)*
Noise-aware training, robust cross-attention, fixed quantization bounds, channel coding, and a no-channel control. Keep it to that list.

---

## Lines to never say

- "Cosine similarity is useless." Say it's **not enough on its own**.
- "This works for 6G." Say it **shows what 6G metrics need**.
- "The clean channel is perfect." Say **the clean row is one example sentence**.
- Any number that's not in the paper or this sheet.
