import os
import numpy as np
import pandas as pd
import torchvision.transforms as T
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.special import logsumexp
from PIL import Image, ImageDraw, ImageFont
from collections import defaultdict

class OCRDataset(Dataset):
    def __init__(self, img_dir, label_dir, img_height=32, img_width=100,
                 charset="0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.img_height = img_height
        self.img_width = img_width

        self.CHARS = charset
        self.CHAR2LABEL = {c: i+1 for i, c in enumerate(self.CHARS)}  # +1 để dành 0 cho blank
        self.LABEL2CHAR = {i+1: c for i, c in enumerate(self.CHARS)}

        self.samples = []
        for fname in os.listdir(img_dir):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                base = os.path.splitext(fname)[0]
                img_path = os.path.join(img_dir, fname)
                label_path = os.path.join(label_dir, base + ".txt")
                if os.path.exists(label_path):
                    self.samples.append((img_path, label_path))

        self.transform = T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((self.img_height, self.img_width)),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ])

    def encode_label(self, text):
        return [self.CHAR2LABEL[c] for c in text if c in self.CHAR2LABEL]

    def decode_label(self, labels):
        return ''.join([self.LABEL2CHAR[l] for l in labels if l in self.LABEL2CHAR])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        img = Image.open(img_path).convert("L")
        img = self.transform(img)

        with open(label_path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        label = torch.tensor(self.encode_label(text), dtype=torch.long)
        return img, label, text

def make_ocr_collate_fn(seq_len):
    def ocr_collate_fn(batch):
        imgs, labels, texts = zip(*batch)
        imgs = torch.stack(imgs, dim=0)

        label_lengths = [len(l) for l in labels]
        labels_concat = torch.cat(labels, dim=0) if len(labels) > 0 else torch.tensor([], dtype=torch.long)

        batch_size = imgs.size(0)
        input_lengths = torch.full(size=(batch_size,), fill_value=seq_len, dtype=torch.long)

        return imgs, labels_concat, input_lengths, torch.tensor(label_lengths, dtype=torch.long), texts
    return ocr_collate_fn

class CRNN(nn.Module):
    def __init__(self, img_channel, img_height, img_width, num_class,
                 map_to_seq_hidden=64, rnn_hidden=256, leaky_relu=False):
        super(CRNN, self).__init__()

        self.cnn, (output_channel, output_height, output_width) = \
            self._cnn_backbone(img_channel, img_height, img_width, leaky_relu)

        self.map_to_seq = nn.Linear(output_channel * output_height, map_to_seq_hidden)

        self.rnn1 = nn.LSTM(map_to_seq_hidden, rnn_hidden, bidirectional=True, batch_first=True)
        self.rnn2 = nn.LSTM(2 * rnn_hidden, rnn_hidden, bidirectional=True, batch_first=True)

        self.dense = nn.Linear(2 * rnn_hidden, num_class)

    def _cnn_backbone(self, img_channel, img_height, img_width, leaky_relu):
        channels = [img_channel, 64, 128, 256, 256, 512, 512, 512]
        kernel_sizes = [3, 3, 3, 3, 3, 3, 2]
        paddings = [1, 1, 1, 1, 1, 1, 0]

        cnn = nn.Sequential()

        def conv_relu(i, batch_norm=False):
            in_c = channels[i]
            out_c = channels[i+1]
            cnn.add_module(f'conv{i}', nn.Conv2d(in_c, out_c, kernel_sizes[i], stride=1, padding=paddings[i]))
            if batch_norm:
                cnn.add_module(f'bn{i}', nn.BatchNorm2d(out_c))
            act = nn.LeakyReLU(0.2, inplace=True) if leaky_relu else nn.ReLU(inplace=True)
            cnn.add_module(f'relu{i}', act)

        conv_relu(0)
        cnn.add_module('pool0', nn.MaxPool2d(2, 2))

        conv_relu(1)
        cnn.add_module('pool1', nn.MaxPool2d(2, 2))

        conv_relu(2)
        conv_relu(3)
        cnn.add_module('pool2', nn.MaxPool2d((2, 1)))

        conv_relu(4, batch_norm=True)
        conv_relu(5, batch_norm=True)
        cnn.add_module('pool3', nn.MaxPool2d((2, 1)))

        conv_relu(6)

        with torch.no_grad():
            dummy = torch.zeros(1, img_channel, img_height, img_width)
            feat = cnn(dummy)
            _, c, h, w = feat.size()

        return cnn, (c, h, w)

    def forward(self, x):
        # CNN feature map
        x = self.cnn(x)                     # [B, C, H, W]
        b, c, h, w = x.size()

        # convert to sequence
        x = x.permute(0, 3, 1, 2)           # [B, W, C, H]
        x = x.reshape(b, w, c*h)            # [B, W, C*H]
        x = self.map_to_seq(x)              # [B, W, map_to_seq_hidden]

        # RNN
        x, _ = self.rnn1(x)
        x, _ = self.rnn2(x)

        x = self.dense(x)
        x = x.permute(1, 0, 2)

        return x

NINF = -float("inf")

"""
def logsumexp(a):
    if not a:
        return NINF
    m = max(a)
    if m == NINF:
        return NINF
    return m + math.log(sum(math.exp(x - m) for x in a))

def prefix_beam_search(emission_log_prob, beam_size=10, blank=0, emission_threshold=-float("inf")):
    T, C = emission_log_prob.shape
    beams = [(tuple(), (0.0, NINF))]  # (prefix, (p_blank, p_nonblank))

    for t in range(T):
        new_beams = defaultdict(lambda: (NINF, NINF))
        for prefix, (p_b, p_nb) in beams:
            for c in range(C):
                log_p = emission_log_prob[t, c]
                if log_p < emission_threshold:
                    continue

                end_t = prefix[-1] if prefix else None
                nb_p_b, nb_p_nb = new_beams[prefix]

                if c == blank:
                    # blank: prefix stays the same
                    new_beams[prefix] = (
                        logsumexp([nb_p_b, p_b + log_p, p_nb + log_p]),
                        nb_p_nb
                    )
                else:
                    if c == end_t:
                        # same char as last → only extend if prev ended with blank
                        new_beams[prefix] = (
                            nb_p_b,
                            logsumexp([nb_p_nb, p_nb + log_p, p_b + log_p])
                        )
                    else:
                        # extend prefix with new char
                        new_prefix = prefix + (c,)
                        nb_p_b2, nb_p_nb2 = new_beams[new_prefix]
                        new_beams[new_prefix] = (
                            nb_p_b2,
                            logsumexp([nb_p_nb2, p_b + log_p, p_nb + log_p])
                        )

        beams = sorted(
            new_beams.items(),
            key=lambda x: logsumexp(x[1]),
            reverse=True
        )[:beam_size]



    return list(beams[0][0])
"""
class BeamSearchDecoder:
    def __init__(self, beam_size=10, blank=0, emission_threshold=-float("inf")):
        self.beam_size = beam_size
        self.blank = blank
        self.emission_threshold = emission_threshold

    def _reconstruct(self, prefix):
        result = []
        prev = None
        for p in prefix:
            if p != self.blank and p != prev:
                result.append(p)
            prev = p
        return result

    def beam_search_decode(self, emission_log_prob):
        T, C = emission_log_prob.shape
        beams = [([], 0.0)]

        for t in range(T):
            new_beams = []
            for prefix, acc_log_prob in beams:
                for c in range(C):
                    log_prob = emission_log_prob[t, c]
                    if log_prob < self.emission_threshold:
                        continue
                    new_prefix = prefix + [c]
                    new_acc_log_prob = acc_log_prob + log_prob
                    new_beams.append((new_prefix, new_acc_log_prob))

            # Giữ lại top beam_size
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:self.beam_size]

        total_accu_log_prob = {}
        for prefix, accu_log_prob in beams:
            labels = tuple(self._reconstruct(prefix))
            total_accu_log_prob[labels] = logsumexp([
                accu_log_prob,
                total_accu_log_prob.get(labels, NINF)
            ])

        # Lấy top 1
        labels_beams = [(list(labels), accu_log_prob)
                        for labels, accu_log_prob in total_accu_log_prob.items()]
        labels_beams.sort(key=lambda x: x[1], reverse=True)

        return labels_beams[0][0]
def train(model, train_loader, criterion, optimizer, device, epoch, seq_len):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for imgs, labels_concat, input_lengths, label_lengths, texts in train_loader:
        imgs = imgs.to(device)
        labels_concat = labels_concat.to(device)
        input_lengths = input_lengths.to(device)
        label_lengths = label_lengths.to(device)

        # Forward
        outputs = model(imgs)  # [T, B, C]
        log_probs = F.log_softmax(outputs, dim=2)

        loss = criterion(log_probs, labels_concat, input_lengths, label_lengths)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    print(f"Epoch [{epoch}], Avg Loss: {avg_loss:.4f}")
    return avg_loss
def evaluate_beam(model, val_loader, criterion, device, dataset, seq_len, beam_size=10):
    model.eval()
    total_loss = 0.0
    all_gt, all_pred = [], []

    decoder = BeamSearchDecoder(beam_size=beam_size, blank=0)  # tạo decoder 1 lần

    with torch.no_grad():
        for imgs, labels_concat, input_lengths, label_lengths, texts in val_loader:
            imgs = imgs.to(device)
            labels_concat = labels_concat.to(device)
            input_lengths = input_lengths.to(device)
            label_lengths = label_lengths.to(device)

            outputs = model(imgs)   # [T, B, C]
            log_probs = F.log_softmax(outputs, dim=2)
            loss = criterion(log_probs, labels_concat, input_lengths, label_lengths)
            total_loss += loss.item()

            # chuyển về [B, T, C]
            log_probs = log_probs.permute(1, 0, 2).cpu().numpy()

            preds = []
            for b in range(log_probs.shape[0]):
                best_seq = decoder.beam_search_decode(log_probs[b])  # [T, C] → list[int]
                text = ''.join([dataset.LABEL2CHAR.get(i, '') for i in best_seq])
                preds.append(text)

            all_gt.extend(texts)
            all_pred.extend(preds)

    avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    print(f"Validation Loss: {avg_loss:.4f}")
    for gt, pred in zip(all_gt[:8], all_pred[:8]):
        print(f"GT: {gt} | Pred: {pred}")
    return avg_loss
