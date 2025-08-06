"""
MS COCO Image Captioning - Simple Data Preparation Module

This is a simplified version that can work without TensorFlow for testing purposes.
For full functionality, use the main data_preparation.py file.
"""

import os
import json
import pickle
import re
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Simple tokenizer implementation for testing without TensorFlow
class SimpleTokenizer:
    """Simple tokenizer implementation for testing without TensorFlow."""
    
    def __init__(self, num_words=None, oov_token="<unk>"):
        self.num_words = num_words
        self.oov_token = oov_token
        self.word_index = {}
        self.index_word = {}
        self.word_counts = {}
        
    def fit_on_texts(self, texts):
        """Fit the tokenizer on texts."""
        # Count word frequencies
        for text in texts:
            words = text.split()
            for word in words:
                self.word_counts[word] = self.word_counts.get(word, 0) + 1
        
        # Sort by frequency and create word index
        sorted_words = sorted(self.word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Add special tokens
        self.word_index['<pad>'] = 0
        self.word_index['<unk>'] = 1
        self.word_index['<start>'] = 2
        self.word_index['<end>'] = 3
        
        # Add words up to num_words limit
        for i, (word, count) in enumerate(sorted_words):
            if self.num_words and len(self.word_index) >= self.num_words:
                break
            if word not in self.word_index:
                self.word_index[word] = len(self.word_index)
        
        # Create reverse mapping
        self.index_word = {v: k for k, v in self.word_index.items()}
        
    def texts_to_sequences(self, texts):
        """Convert texts to sequences."""
        sequences = []
        for text in texts:
            words = text.split()
            sequence = []
            for word in words:
                if word in self.word_index:
                    sequence.append(self.word_index[word])
                else:
                    sequence.append(self.word_index[self.oov_token])
            sequences.append(sequence)
        return sequences

def pad_sequences(sequences, maxlen=None, padding='post', truncating='post', value=0):
    """Simple implementation of pad_sequences."""
    if maxlen is None:
        maxlen = max(len(seq) for seq in sequences)
    
    padded_sequences = []
    for seq in sequences:
        if len(seq) > maxlen:
            if truncating == 'post':
                seq = seq[:maxlen]
            else:
                seq = seq[-maxlen:]
        else:
            if padding == 'post':
                seq = seq + [value] * (maxlen - len(seq))
            else:
                seq = [value] * (maxlen - len(seq)) + seq
        padded_sequences.append(seq)
    
    return np.array(padded_sequences)

class SimpleMSCOCODataPreparation:
    """
    Simplified version of MS COCO data preparation that works without TensorFlow.
    """
    
    def __init__(self, 
                 annotations_path='captions_train2014.json',
                 images_dir='train2014',
                 output_dir='processed_data',
                 vocab_size=10000,
                 max_caption_length=None,
                 image_size=(299, 299)):
        """
        Initialize the data preparation pipeline.
        """
        self.annotations_path = annotations_path
        self.images_dir = images_dir
        self.output_dir = output_dir
        self.vocab_size = vocab_size
        self.max_caption_length = max_caption_length
        self.image_size = image_size
        
        # Initialize containers
        self.captions_data = {}
        self.cleaned_captions = {}
        self.tokenizer = None
        self.max_length = None
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
    def load_annotations(self):
        """Load and parse the MS COCO caption annotations."""
        print("Loading caption annotations...")
        
        try:
            with open(self.annotations_path, 'r', encoding='utf-8') as f:
                annotations = json.load(f)
            
            # Group captions by image_id
            for annotation in annotations['annotations']:
                image_id = annotation['image_id']
                caption = annotation['caption']
                
                if image_id not in self.captions_data:
                    self.captions_data[image_id] = []
                
                self.captions_data[image_id].append(caption)
            
            print(f"Loaded {len(self.captions_data)} unique images with captions")
            print(f"Total captions: {sum(len(captions) for captions in self.captions_data.values())}")
            
            return self.captions_data
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Annotations file not found: {self.annotations_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format in: {self.annotations_path}")
    
    def clean_caption(self, caption):
        """Clean a single caption."""
        # Convert to lowercase
        caption = caption.lower()
        
        # Remove punctuation except apostrophes and hyphens within words
        caption = re.sub(r'[^\w\s\'-]', '', caption)
        
        # Remove extra whitespace
        caption = re.sub(r'\s+', ' ', caption).strip()
        
        # Add start and end tokens
        caption = f"<start> {caption} <end>"
        
        return caption
    
    def clean_all_captions(self):
        """Clean all captions in the dataset."""
        print("Cleaning captions...")
        
        for image_id, captions in tqdm(self.captions_data.items(), desc="Cleaning captions"):
            self.cleaned_captions[image_id] = [self.clean_caption(caption) for caption in captions]
        
        print(f"Cleaned {sum(len(captions) for captions in self.cleaned_captions.values())} captions")
        
        return self.cleaned_captions
    
    def prepare_tokenizer(self):
        """Create and fit the tokenizer on all cleaned captions."""
        print("Preparing tokenizer...")
        
        # Collect all captions for tokenizer fitting
        all_captions = []
        for captions in self.cleaned_captions.values():
            all_captions.extend(captions)
        
        # Initialize and fit tokenizer
        self.tokenizer = SimpleTokenizer(num_words=self.vocab_size, oov_token="<unk>")
        self.tokenizer.fit_on_texts(all_captions)
        
        # Determine maximum caption length
        caption_lengths = [len(caption.split()) for caption in all_captions]
        self.max_length = max(caption_lengths) if self.max_caption_length is None else self.max_caption_length
        
        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        print(f"Maximum caption length: {self.max_length}")
        
        return self.tokenizer
    
    def tokenize_captions(self):
        """Tokenize all captions and pad sequences."""
        print("Tokenizing and padding captions...")
        
        # Prepare data for tokenization
        captions_list = []
        image_ids_list = []
        
        for image_id, captions in self.cleaned_captions.items():
            for caption in captions:
                captions_list.append(caption)
                image_ids_list.append(image_id)
        
        # Tokenize
        sequences = self.tokenizer.texts_to_sequences(captions_list)
        
        # Pad sequences
        padded_sequences = pad_sequences(sequences, maxlen=self.max_length, padding='post')
        
        print(f"Tokenized and padded {len(padded_sequences)} caption sequences")
        
        return padded_sequences, image_ids_list
    
    def create_dummy_images(self, image_ids_list):
        """Create dummy image data for testing (since we can't process real images without TensorFlow)."""
        print("Creating dummy image data for testing...")
        
        # Create a set of unique image IDs
        unique_image_ids = list(set(image_ids_list))
        
        # Create dummy images (random arrays)
        dummy_images = np.random.rand(len(unique_image_ids), *self.image_size, 3)
        valid_image_ids = unique_image_ids
        valid_caption_indices = []
        
        # Create mapping for caption indices
        for i, img_id in enumerate(image_ids_list):
            if img_id in unique_image_ids:
                valid_caption_indices.append(i)
        
        print(f"Created {len(dummy_images)} dummy images")
        
        return dummy_images, valid_image_ids, valid_caption_indices
    
    def save_processed_data(self, padded_sequences, image_ids_list, processed_images, valid_caption_indices):
        """Save all processed data to files."""
        print("Saving processed data...")
        
        # Filter sequences to only include valid captions
        valid_sequences = padded_sequences[valid_caption_indices]
        valid_image_ids = [image_ids_list[i] for i in valid_caption_indices]
        
        # Save tokenizer
        tokenizer_path = os.path.join(self.output_dir, 'tokenizer.pickle')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        
        # Save cleaned captions
        captions_path = os.path.join(self.output_dir, 'cleaned_captions.json')
        with open(captions_path, 'w', encoding='utf-8') as f:
            json.dump(self.cleaned_captions, f, indent=2)
        
        # Save padded sequences
        sequences_path = os.path.join(self.output_dir, 'padded_sequences.npy')
        np.save(sequences_path, valid_sequences)
        
        # Save image IDs
        image_ids_path = os.path.join(self.output_dir, 'image_ids.json')
        with open(image_ids_path, 'w') as f:
            json.dump(valid_image_ids, f)
        
        # Save processed images
        images_path = os.path.join(self.output_dir, 'processed_images.npy')
        np.save(images_path, processed_images)
        
        # Save metadata
        metadata = {
            'vocab_size': len(self.tokenizer.word_index) + 1,  # +1 for padding token
            'max_caption_length': self.max_length,
            'num_images': len(processed_images),
            'num_captions': len(valid_sequences),
            'image_size': self.image_size,
            'note': 'Dummy images created for testing without TensorFlow'
        }
        
        metadata_path = os.path.join(self.output_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Data saved to {self.output_dir}/")
        print(f"Metadata: {metadata}")
    
    def run_full_pipeline(self):
        """Execute the complete data preparation pipeline."""
        print("Starting MS COCO data preparation pipeline (Simple Version)...")
        print("=" * 50)
        
        # Step 1: Load annotations
        self.load_annotations()
        
        # Step 2: Clean captions
        self.clean_all_captions()
        
        # Step 3: Prepare tokenizer
        self.prepare_tokenizer()
        
        # Step 4: Tokenize and pad captions
        padded_sequences, image_ids_list = self.tokenize_captions()
        
        # Step 5: Create dummy images (since we can't process real images without TensorFlow)
        processed_images, valid_image_ids, valid_caption_indices = self.create_dummy_images(image_ids_list)
        
        # Step 6: Save processed data
        self.save_processed_data(padded_sequences, image_ids_list, processed_images, valid_caption_indices)
        
        print("=" * 50)
        print("Data preparation pipeline completed successfully!")
        print("Note: Dummy images were created since TensorFlow is not available.")
        print("For real image processing, install TensorFlow and use data_preparation.py")
        
        return {
            'num_images': len(processed_images),
            'num_captions': len(padded_sequences[valid_caption_indices]),
            'vocab_size': len(self.tokenizer.word_index),
            'max_caption_length': self.max_length
        }


def main():
    """Main function to run the simple data preparation pipeline."""
    # Initialize the data preparation pipeline
    data_prep = SimpleMSCOCODataPreparation(
        annotations_path='captions_train2014.json',
        images_dir='train2014',
        output_dir='processed_data',
        vocab_size=10000,
        max_caption_length=None,
        image_size=(299, 299)
    )
    
    # Run the complete pipeline
    summary = data_prep.run_full_pipeline()
    
    print("\nPipeline Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main() 