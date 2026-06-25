"""Live Kafka smoke test for mode-isolated inference and training topics."""

import sys
import time
import uuid
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from common.io.kafka_client import KafkaConsumer, KafkaProducer  # noqa: E402


def consume_until(consumer, method, expected_id, mode):
    for _ in range(10):
        messages = list(method(timeout_ms=500, max_messages=10, mode=mode))
        for message in messages:
            if message.get("video_id") == expected_id or message.get("job_id") == expected_id:
                return message
    raise AssertionError(f"Kafka message not received for {expected_id}")


def main() -> None:
    marker = uuid.uuid4().hex
    producer = KafkaProducer()
    consumer = KafkaConsumer(group_id=f"mode-smoke-{marker}", auto_offset_reset="latest")

    # Establish assignments before publishing so "latest" consumes only this run.
    for mode in ("ultra_light", "balanced"):
        list(consumer.consume_inference_tasks(timeout_ms=100, max_messages=1, mode=mode))
        list(consumer.consume_training_tasks(timeout_ms=100, max_messages=1, mode=mode))

    time.sleep(1)
    for mode in ("ultra_light", "balanced"):
        video_id = f"mock://kafka/{marker}/{mode}"
        job_id = f"kafka-{marker}-{mode}"
        assert producer.send_inference_task(
            video_id, mode, f"sample-{marker}-{mode}", {"smoke_test": True}
        )
        assert producer.send_training_task(
            job_id,
            "train_fusion",
            mode,
            epochs=1,
            config={"smoke_test": True, "distributed_backend": "spark"},
        )

        inference = consume_until(consumer, consumer.consume_inference_tasks, video_id, mode)
        training = consume_until(consumer, consumer.consume_training_tasks, job_id, mode)
        assert inference["mode"] == mode
        assert training["mode"] == mode
        assert training["config"]["distributed_backend"] == "spark"

    producer.close()
    consumer.close()
    print("Kafka mode isolation smoke test passed for inference and training")


if __name__ == "__main__":
    main()
