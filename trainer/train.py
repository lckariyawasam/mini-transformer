import logging
import torch
from tqdm import tqdm

from utils import perplexity

logger = logging.getLogger(__name__)


def training_loop(model, optimizer, criterion, lr_scheduler, train_dataloader, test_dataloader, device, num_epochs=10, metrics_logger=None):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for x, y in progress:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            lr_scheduler.step()  # Advance the LR schedule once per optimizer step

            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_dataloader)
        train_ppl = perplexity(avg_loss)
        logger.info(f'Epoch [{epoch + 1}/{num_epochs}], Average Loss: {avg_loss:.4f}, Perplexity: {train_ppl:.2f}, Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')


        # Evaluate on the test set
        model.eval()
        with torch.no_grad():
            total_test_loss = 0
            total_test_samples = 0
            for x, y in test_dataloader:
                x, y = x.to(device), y.to(device)
                output = model(x)
                test_loss = criterion(output.view(-1, output.size(-1)), y.view(-1))
                # Weight by batch size: the strided validation set does not drop
                # its last (partial) batch, so a plain mean over batches would
                # over-weight the tail.
                total_test_loss += test_loss.item() * x.size(0)
                total_test_samples += x.size(0)

            avg_test_loss = total_test_loss / total_test_samples
            test_ppl = perplexity(avg_test_loss)
            logger.info(f'Epoch [{epoch + 1}/{num_epochs}], Average Test Loss: {avg_test_loss:.4f}, Perplexity: {test_ppl:.2f}')

        if metrics_logger is not None:
            metrics_logger.log(
                epoch=epoch + 1,
                train_loss=avg_loss,
                val_loss=avg_test_loss,
                train_perplexity=train_ppl,
                val_perplexity=test_ppl,
            )