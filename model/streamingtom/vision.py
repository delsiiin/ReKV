"""SigLIP final-layer incoming attention and OneVision visual token pooling."""
import torch


def attention_with_importance(attention, states):
    shape = (*states.shape[:2], attention.num_heads, attention.head_dim)
    q, k, v = [proj(states).view(shape).transpose(1, 2).float()
               for proj in (attention.q_proj, attention.k_proj, attention.v_proj)]
    # Two passes over 32-key chunks, as in the reference SigLipAttention.
    # The first computes the softmax normalizer for every (head, query).
    maximum = None
    for keys in k.split(32, dim=2):
        scores = (q @ keys.transpose(-1, -2)) * attention.scale
        chunk_max = scores.amax(dim=-1)
        if maximum is None:
            maximum = chunk_max
            normalizer = torch.exp(scores - maximum.unsqueeze(-1)).sum(dim=-1)
        else:
            new_max = torch.maximum(maximum, chunk_max)
            normalizer = normalizer * torch.exp(maximum - new_max)
            normalizer += torch.exp(scores - new_max.unsqueeze(-1)).sum(dim=-1)
            maximum = new_max

    output = torch.zeros_like(q)
    importance = []
    normalizer = normalizer.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)
    for keys, values in zip(k.split(32, dim=2), v.split(32, dim=2)):
        scores = (q @ keys.transpose(-1, -2)) * attention.scale
        probs = torch.exp(scores - maximum.unsqueeze(-1)) / normalizer
        output += probs @ values
        importance.append(probs.sum(dim=(1, 2)))
    scores = torch.cat(importance, dim=-1) / (q.size(1) * q.size(2))
    output = output.to(states.dtype).transpose(1, 2).reshape_as(states)
    return attention.out_proj(output), scores.to(states.dtype)


def encode_frames(backbone, pixels):
    vision = backbone.vision_tower.vision_model
    states = vision.embeddings(pixels)
    # The HF OneVision checkpoint already omits SigLIP's original last layer.
    layers = vision.encoder.layers
    for layer in layers[:-1]:
        states = layer(states, attention_mask=None)
    last = layers[-1]
    output, importance = attention_with_importance(last.self_attn, last.layer_norm1(states))
    states = states + output
    states = states + last.mlp(last.layer_norm2(states))
    features = backbone.multi_modal_projector(states)
    return backbone.apply_pooling(features), backbone.apply_pooling(importance.unsqueeze(-1)).squeeze(-1)
