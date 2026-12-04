"""
Train a web agent with TRL's GRPOTrainer.

This shows the complete pipeline:
1. Define browser tasks as a TRL environment
2. The model calls tools (click, type, press, scroll, open, done)
3. GRPO optimizes the model from browser interaction rewards

Usage:
    pip install trl transformers peft
    python examples/train_with_trl.py
"""

from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig

from webgyms.trl_env import WebBrowseTask, WebSearchTask


# -- Define tasks --
tasks = Dataset.from_dict({
    "prompt": [
        [{"role": "user", "content": "Search Google for 'reinforcement learning' and report the first result."}],
        [{"role": "user", "content": "Open Wikipedia and search for 'penguin'. What is the first sentence?"}],
        [{"role": "user", "content": "Go to news.ycombinator.com and read the top headline."}],
        [{"role": "user", "content": "Open Google and search for 'python programming'. Click the first result."}],
    ],
    "url": [
        "https://www.google.com",
        "https://en.wikipedia.org",
        "https://news.ycombinator.com",
        "https://www.google.com",
    ],
})


# -- Custom reward: check if the agent completed the task --
def task_completion_reward(completions, **kwargs):
    """Reward based on whether the agent called done() with a result."""
    rewards = []
    for completion in completions:
        if "Task marked complete" in completion:
            rewards.append(1.0)
        elif "done(" in completion:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


# -- Train --
config = GRPOConfig(
    output_dir="./results",
    max_steps=200,
    max_tool_calling_iterations=10,  # max browser interactions per task
    num_generations=4,               # 4 rollouts per prompt
    max_completion_length=2048,
    loss_type="grpo",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    log_completions=True,
    logging_steps=10,
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",  # small model for demo
    args=config,
    reward_funcs=task_completion_reward,
    environment_factory=WebBrowseTask,     # browser env with tools
    train_dataset=tasks,
)

trainer.train()
print("Training complete! Model saved to ./results")
