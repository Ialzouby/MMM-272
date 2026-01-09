import torch
from torch import nn
from transformers import AutoTokenizer


class MSCompatibilityWrapper(nn.Module):
    """
    Makes MotionStreamer’s evaluator fully compatible with MMM’s evaluator API.
    Provides:
        - encode_text()
        - encode_motion()
        - get_co_embeddings()
    """

    def __init__(self, textencoder, motionencoder, device):
        super().__init__()
        self.textencoder = textencoder
        self.motionencoder = motionencoder
        self.device = device

        # DistilBERT tokenizer (MotionStreamer uses this)
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    # -----------------------------------------------------------
    # TEXT ENCODING (REAL CAPTIONS)
    # -----------------------------------------------------------

    def encode_text(self, captions):
        """
        Normalize captions, then let MotionStreamer tokenize internally.
        """

        # Normalize into list[str]
        if isinstance(captions, str):
            captions = [captions]
        elif isinstance(captions, (list, tuple)):
            if len(captions) > 0 and isinstance(captions[0], (list, tuple)):
                # list of token lists -> join
                captions = [" ".join([str(w) for w in cap]) for cap in captions]
            elif not isinstance(captions[0], str):
                captions = [str(c) for c in captions]
        else:
            captions = [str(captions)]

        # DO NOT TOKENIZE HERE
        # MotionStreamer will call its own tokenizer internally.

        with torch.no_grad():
            et = self.textencoder(captions)   # <--- pass raw strings

        return et.loc


    # -----------------------------------------------------------
    # MOTION ENCODING
    # -----------------------------------------------------------
    def encode_motion(self, motion, lengths):
        """
        Ensure lengths and motion are on the same device.
        """
        lengths = lengths.to(self.device)
        motion = motion.to(self.device)

        with torch.no_grad():
            out = self.motionencoder(motion, lengths)

        # MotionStreamer returns distribution
        return out.loc

    # -----------------------------------------------------------
    # MMM EXPECTS THIS FUNCTION
    # -----------------------------------------------------------
    def get_co_embeddings(self,
                          word_embeddings,  # ignored
                          pos_one_hots,     # ignored
                          sent_len,         # ignored
                          motion,
                          m_length,
                          captions=None):
        """
        MMM calls:
            et, em = eval_wrapper.get_co_embeddings(...)

        We therefore must return:
            - et: text embedding (REAL captions)
            - em: motion embedding
        """

        if captions is None:
            # fallback dummy text (should never be used in real eval)
            batch_size = motion.shape[0]
            captions = ["a person is moving"] * batch_size

        # Encode REAL text captions
        et = self.encode_text(captions)

        # Encode motion
        em = self.encode_motion(motion, m_length)

        return et, em
