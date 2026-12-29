# Presentation prep: every term on the slides, two levels deep

For each term: **L1** is the one-line answer, **L2** is what to say if someone pushes further.
Ordered by the slide where the term first appears.

---

## Slide 3: Introduction

**Semantic communication**
- L1: Sending the *meaning* of a message instead of guaranteeing every bit arrives correctly.
- L2: Shannon's classic theory (Level A) only cares about bit accuracy. Weaver described a second level, the semantic level: did the receiver understand what was meant? Semantic systems send learned representations of content, so a few bit errors are fine if the meaning survives. It can save bandwidth because you skip what isn't needed to understand the message.

**DeepSC [1]**
- L1: The first well-known deep-learning semantic communication system for text (Xie et al., 2021).
- L2: It uses a transformer as a joint semantic and channel encoder, trained end to end over AWGN and fading channels. It recovers sentences well at low SNR and was compared against classic source coding plus channel coding. It's the baseline everyone in this field cites.

**6G and bandwidth efficiency [3]**
- L1: 6G research treats semantic communication as a way to move more useful information per unit of bandwidth.
- L2: As the number of devices grows, sending every raw bit doesn't scale. Surveys like Chaccour et al. argue that knowledge-driven communication ("less data, more knowledge") is a core 6G direction.

**Transformer [4]**
- L1: A neural network built on attention, where each token looks at all the other tokens to decide what matters.
- L2: No recurrence, so it processes sequences in parallel during training. Attention is softmax(QKᵀ/√d_k)V: queries are compared against keys, and the scores weight the values.

**Encoder and decoder**
- L1: The encoder turns the input sentence into vectors. The decoder turns vectors back into a sentence.
- L2: In our system the encoder is the transmitter and the decoder is the receiver. The encoder uses bidirectional self-attention, so it sees the whole sentence. The decoder uses causal (masked) self-attention plus cross-attention to the encoder output.

**T5 / T5-small [5]**
- L1: Google's "Text-to-Text Transfer Transformer": every task is framed as text in, text out.
- L2: T5-small has about 60M parameters and a hidden size of d = 512. It uses relative position biases instead of absolute position embeddings. We used it because it's an open, well-understood encoder-decoder that fits on modest hardware.

**Hidden states**
- L1: The vectors the encoder produces, one 512-number vector per token. That matrix H (T × 512) is our payload.
- L2: They're continuous (floating point), so we have to quantize them to bits before we can transmit them.

**Token / token by token**
- L1: A token is a word or piece of a word. The decoder writes one token at a time.
- L2: T5 uses a SentencePiece vocabulary of 32k subword units, so "telecommunications" may be several tokens. That's why the 10 dB output shows "tele tele".

**Generative vs. retrieval receiver**
- L1: Generative means the receiver writes new text. Retrieval means it picks the closest sentence from a stored list.
- L2: Generative receivers handle any sentence, but they can fail badly. Retrieval is limited to its database but always returns a valid sentence. That's why retrieval is our fallback.

**Synchronized database**
- L1: A shared list of sentences that both ends must hold for retrieval to work.
- L2: Keeping it in sync is costly, and it can't cover open-ended language. Generative receivers remove that requirement.

**Rayleigh fading**
- L1: A channel model where the signal strength randomly fluctuates because of multipath (reflections), with no direct line of sight.
- L2: The channel coefficient h is complex Gaussian, h ~ CN(0, 1), so |h| follows a Rayleigh distribution. Deep fades make some symbols almost unreadable.

**AWGN**
- L1: Additive white Gaussian noise: random noise added on top of the signal.
- L2: "White" means equal power at all frequencies, "Gaussian" means normally distributed amplitude. Here n ~ CN(0, σ²) with σ² = 1/SNR.

**SNR / dB**
- L1: Signal-to-noise ratio, how strong the signal is compared with the noise. Higher is better.
- L2: dB is 10·log₁₀(ratio). 20 dB = 100× signal power over noise, 10 dB = 10×, 0 dB = equal power.

---

## Slide 4: Motivation and Related Work

**JSCC / robust text links [7]**
- L1: Joint source-channel coding: compress and protect the data in one learned step instead of two separate ones.
- L2: Classic systems design compression (source coding) and error protection (channel coding) separately. Learned JSCC often does better at low SNR because it degrades gracefully instead of failing at a cliff.

**Mem-DeepSC [8]**
- L1: DeepSC with a memory module, so the receiver can use context from earlier messages.
- L2: Useful for conversations or multi-sentence tasks, where one noisy message can be interpreted using what came before.

**BERT cosine similarity [9]**
- L1: The usual way to score semantic links: embed sent and received text (or vectors) and compare the angle between them.
- L2: Cosine = (a·b)/(‖a‖‖b‖): 1 means the same direction, 0 means unrelated. In our paper it's computed between H and Ĥ, the hidden states, *before* the decoder writes anything. That's the core of the evaluation gap.

**Autoregressive / "feeds on its own outputs"**
- L1: Each new token is predicted from the tokens already generated.
- L2: p(y | Ĥ) = ∏ p(y_t | y_<t, Ĥ). If one token is wrong, every later token is conditioned on that mistake.

**0.71 / 60%**
- L1: At 10 dB, cosine similarity is 0.71 (looks okay) while 60% of decoded outputs collapse.
- L2: This single pair of numbers is the paper's main claim: embedding similarity and actual output quality disagree.

---

## Slide 5: System Model (and hidden slides 13 and 14)

**8-bit uniform quantization**
- L1: Map each floating-point value to one of 256 levels so it can be sent as 8 bits.
- L2: H_q = ⌊(H − H_min)/(H_max − H_min) × (2⁸ − 1)⌋. H_min and H_max are batch-level scalars shared with the receiver, which uses them to dequantize.

**BPSK**
- L1: Binary phase shift keying: bit 0 → −1, bit 1 → +1. One bit per symbol.
- L2: The simplest and most robust modulation. We picked it so the modulation wasn't a variable in the study.

**MMSE equalizer**
- L1: Undoes the fading by dividing out h, but balances that against noise so it doesn't blow up weak symbols.
- L2: ŝ = h*·r / (|h|² + σ²). A zero-forcing equalizer (r/h) would amplify noise in deep fades. The σ² term in the MMSE version prevents that.

**Dequantization, Ĥ**
- L1: Turn the received bits back into floating-point vectors. Ĥ ("H-hat") is the noisy estimate of H.
- L2: Bit errors in the high bits of a value cause large jumps, so the error in Ĥ isn't uniform.

**No channel coding / FEC, LDPC, Polar**
- L1: We sent the bits uncoded on purpose. LDPC and Polar codes are the error-correcting codes used in 5G.
- L2: Coding would move the SNR where collapse starts, but once errors get through, the decoder fails the same way. We wanted to see the raw failure mode. (LDPC is used for 5G data channels, Polar for control channels.)

**Cross-attention, Q, K, V**
- L1: The decoder's way of reading the received payload: queries from its own tokens, keys and values from Ĥ.
- L2: K = ĤW_K and V = ĤW_V, so noise in Ĥ goes straight into K and V. Q comes from the decoder's own previous tokens.

**inputs_embeds vs. encoder_outputs (hidden slide 14)**
- L1: Two ways to give data to a HuggingFace T5 model. Only encoder_outputs worked for us.
- L2: inputs_embeds feeds vectors into the encoder as if they were word embeddings, so the received states got encoded again and generation broke. encoder_outputs hands Ĥ directly to the decoder's cross-attention, which is where a received payload belongs.

**argmax / greedy decoding, N = 50**
- L1: At each step we take the single most likely token. We stop at the end token or after 50 tokens.
- L2: No beam search or sampling, so the results show the model's raw behavior. The 50-token cap is what turns an infinite loop into a measurable "collapse".

---

## Slide 6: Experimental Setup

**Wikipedia corpus, 4 to 64 characters**
- L1: 10,000 English sentences sampled from a 2.8M-sentence Wikipedia scrape.
- L2: We filtered by length to avoid heavy padding artifacts.

**"paraphrase: " prefix**
- L1: T5 expects a task instruction at the start of the input. We fixed it to paraphrase so the decoder always does one task.
- L2: It explains part of why BLEU is low even at high SNR, since the model is told to reword. The rest is the model itself: a rerun with no channel at all still gave many near-empty outputs.

**MiniLM control (all-MiniLM-L6-v2, 384-d)**
- L1: A small frozen sentence-embedding model used as a retrieval baseline over the same channel.
- L2: It maps each sentence to one 384-number vector and recovers it by nearest-neighbor search (L2-normalized) in a shared database. The paper calls it a RAG-style baseline. It's stable under noise because it can only return real sentences.

**Collapse probability**
- L1: The fraction of outputs that either loop until the 50-token limit or are ungrammatical gibberish.
- L2: It's a behavioral (discrete) metric, unlike cosine, which is continuous. It directly measures "is the output usable?".

**BLEU**
- L1: Counts overlapping word n-grams (1 to 4 words) between the output and the reference.
- L2: It comes from machine translation. It punishes paraphrases even when the meaning is right, which is part of why it's low at 20 dB. Reported on a 0 to 100 scale here.

**ROUGE-L**
- L1: Measures the longest common subsequence of words between output and reference.
- L2: It comes from summarization. Like BLEU it's lexical, so it can't see meaning.

**BERTScore F1 [10]**
- L1: Matches each output token to its most similar reference token using contextual BERT embeddings.
- L2: Precision and recall over those matches combine into F1. It rewards meaning-preserving paraphrases, which is why it was our most reliable quality metric.

**PyTorch / HuggingFace Transformers**
- L1: The deep learning framework and the model library we used.

---

## Slides 7 to 9: Results and Discussion

**Fig. 2 (cosine vs. decoding success)**
- L1: Cosine falls slowly and smoothly; decoding success drops much faster.
- L2: Embedding Fidelity = cosine between H and Ĥ, averaged over 10,000 sentences. Semantic Success = 1 − collapse probability, over 1,000 sentences. Points are every 2 dB. At 10 dB it reads about 0.65 cosine and about 0.26 success.

**Table I**
- L1: Real outputs for one example sentence at each SNR, with the metrics next to them.
- L2: Cosine and collapse are averages over a smaller diagnostic subset (a different run from Fig. 2). BLEU, ROUGE-L and BERTScore are averages over 1,000 sentences, from Table II of the paper (20 to 5 dB only, hence the dashes). Only the generated text is from one sentence.

**Exposure bias**
- L1: The model is trained on correct previous tokens but at inference has to use its own, possibly wrong, ones.
- L2: Known from NLP sequence models. Here the channel noise causes the first mistake, and exposure bias explains why it snowballs instead of recovering.

**Softmax amplification**
- L1: Softmax exponentiates scores, so small changes in QKᵀ can produce large changes in where attention goes.
- L2: Noise shifts the keys outside the range the model saw in training (out-of-distribution), attention lands on the wrong positions, and a wrong token is produced.

**Relative position bias P**
- L1: T5's way of encoding token order: a learned bias added to attention scores based on distance between tokens.
- L2: It's computed at the receiver from sequence length, so the channel can't corrupt it. The damage is only in K and V.

**Anchoring (15 dB)**
- L1: Longer sentences keep more clean tokens, which hold cross-attention in place.
- L2: The output stays grammatical but the content is hallucinated from T5's pretraining, not from the payload. It's fluent but wrong.

**Hallucination**
- L1: Fluent output that isn't supported by the input.

**Threshold near 11 dB**
- L1: At 11 dB, collapse is between 0.43 and 0.63 in every length bucket, from 5 to over 30 tokens (mean 0.49, 30 sentences per bucket).
- L2: Below that, length no longer helps, and collapse heads toward 100% under 10 dB.

**O(N) sequential passes**
- L1: Generating N tokens needs N decoder passes, one after another.
- L2: Outputs that loop never emit an end token, so they run the full 50 steps, the worst case for energy and latency. Gibberish outputs also count as collapsed, but those can stop early.

---

## Slide 10: Conclusion and Future Works

**Edge IoT / URLLC / backhaul**
- L1: Edge IoT = small, power-limited devices. URLLC = ultra-reliable low-latency communication (5G/6G service class). Backhaul = links between base stations and the core network.
- L2: Generative decoding is too costly and fragile for edge IoT and URLLC today. Backhaul has high SNR and plenty of compute, so it suits it better.

**Hybrid fallback receiver**
- L1: Use generation when the channel is good, switch to MiniLM retrieval below about 15 dB.
- L2: Retrieval bounds the worst case: you may get the wrong sentence, but never a loop.

**Penalizing out-of-distribution keys**
- L1: Modify attention so that keys that look unlike anything seen in training get less weight.

**Noise-aware training (representation regularization)**
- L1: Add simulated AWGN to the encoder outputs during training so the decoder learns to tolerate it.

**Stateful memory**
- L1: Keep context across messages (as in Mem-DeepSC) so one noisy step can't derail the whole sequence.

---

## Likely questions and honest answers

- **Why no channel coding?** We wanted the raw failure mode. Coding moves the threshold but doesn't change what happens once errors get through.
- **Why T5-small and not a bigger model?** It's a standard open encoder-decoder with known behavior and runs on modest hardware. Larger models may shift thresholds. We didn't test them.
- **Is Table I one sentence?** No. Only the generated text is one example. Cosine and collapse are averages over a diagnostic subset, and BLEU and BERTScore over 1,000 sentences.
- **Why is BLEU so low even at 20 dB?** Two reasons. The task prefix tells T5 to paraphrase, so exact word overlap drops. And even with no channel, the model gives some near-empty outputs. BERTScore stays near 0.86 because the outputs it can score keep the meaning.
- **Where does 11 dB come from if the sweep is 20/15/10/5/0?** From the separate sequence-length test run at that boundary.
- **Why don't Fig. 2 and Table I give the same numbers?** They're two different runs. Fig. 2 is the large sweep (10,000 sentences for cosine, 1,000 for decoding, every 2 dB). Table I's cosine and collapse come from a smaller diagnostic subset. Both show the same thing: cosine falls slowly while decoding fails much faster.
- **Why does success rise a little below 8 dB in Fig. 2?** It stays under about 0.35 the whole way. The rise most likely comes from how the automatic collapse rule handles very noisy outputs, not from the decoder getting better. (Not verified yet: look at a few 0 dB outputs that were marked as not collapsed before the talk.)
- **Did the hybrid fallback get tested end to end?** The MiniLM control showed retrieval stays stable over the same channel. A full switching receiver is future work.
- **Is cosine useless?** No. Report it, but alongside a behavioral metric like collapse probability and a meaning-level metric like BERTScore.
