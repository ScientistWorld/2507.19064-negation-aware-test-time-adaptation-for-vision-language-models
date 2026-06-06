# Problem Definition

## Research Question

Vision-language models often treat negated language as a bag of words, so they may match an image to a caption that says an object is absent even when that object is present. The task is to make a pretrained image-text model correctly associate images with captions that include explicit negative conditions, and to reject captions that reverse the present and absent concepts.

## Why It Matters

Negation is needed in retrieval, search, and decision support settings where users care about what is not in an image or video. A model that ignores negation can return unsafe or misleading results for queries such as images without a condition, object, or activity.

## Success Criteria

A successful system improves accuracy on negation-conditioned image-text matching while keeping ordinary visual-language matching usable and avoiding large model or data increases. It should also assign low confidence to reversed negation statements that affirm absent concepts and negate present ones.
