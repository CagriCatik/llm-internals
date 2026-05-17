# How to Get the Most Out of a Technical Book

Below are some notes I often share when readers ask how to approach my *Build a Large Language Model from Scratch* book. This is not meant to be a universal method, but it can be a useful starting point.

I use a similar approach when reading technical books myself. For this book in particular, I recommend reading the chapters in order, because each chapter builds on the previous one.

## 1. First read: focus on the big picture

Start by reading the chapter from beginning to end without writing or running any code.

The goal of this first pass is to understand the main ideas, not every detail. Ideally, do this away from your computer. A physical copy works well, but a distraction-free digital device, such as an e-ink tablet, can also work.

Personally, I read both on paper and on an e-ink tablet. Although I have used e-ink tablets since 2018 and try to read on them often, I still find that physical copies help me focus better. That is also why I sometimes print research papers when they are difficult or when I want to understand them deeply.

For the first pass, I recommend a short, focused reading session of about 20 minutes. Avoid overthinking, looking things up, or getting stuck on details. Highlighting or annotating confusing or interesting parts is fine, but save deeper investigation for later.

## 2. Second read: work through the code

On the second read-through, type out and run the code from the chapter.

Copying code is tempting, but retyping it usually helps you think about the implementation more carefully. It prevents you from simply glancing over the code without really understanding it.

If your results differ from the book, first check the book’s GitHub repository and try running the official code. If the results still differ, look for common causes such as package versions, random seeds, CPU versus CUDA behavior, or other environment differences.

If you still cannot resolve the issue, it is reasonable to ask for help through the book forum, GitHub issues or discussions, or, as a last resort, by email.

## 3. Try the exercises

After reading the chapter again and running the code, work through the exercises.

Exercises are useful because they help solidify your understanding and give you a structured way to experiment with the material. If an exercise is too difficult, it is okay to look at the solution, but I recommend giving it a serious attempt first.

## 4. Review your notes and clarify open questions

Once you have read the chapter, run the code, and attempted the exercises, return to your highlights and annotations.

Check whether the confusing parts now make more sense. This is also a good time to look up additional references or search for explanations of anything that still feels unclear.

Even if everything seems clear, you may want to explore related topics that interest you. This is also a good stage to transfer useful insights, code snippets, or observations into your preferred note-taking system.

## 5. Apply the ideas in a project

The earlier steps are about absorbing knowledge. The next step is to use that knowledge.

Try applying ideas from the chapter to your own project, or build a small project using the book’s code as a starting point. The bonus materials can also provide inspiration, since many of them are mini-projects created to explore related questions.

For example, after learning about multi-head attention and implementing an LLM, you might investigate how grouped-query attention performs, or compare RMSNorm with LayerNorm.

Sometimes even small details from a chapter can become useful later. For instance, you might test whether explicitly calling `torch.mps.manual_seed(seed)` makes any difference compared with using only `torch.manual_seed(seed)`.

The main point is to eventually use what you learned, whether that means applying a central concept from the chapter or experimenting with a smaller technical detail.

## Additional thoughts

This process is flexible. If a topic is already familiar or easy, and you are mainly reading the book to reach later chapters, skimming may be enough.

Similarly, if a chapter does not include code, such as an introductory chapter, you can skip the code-related steps.

I hope this approach is useful, and happy reading and learning.
