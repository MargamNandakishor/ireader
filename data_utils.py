"""
Utility functions for MS COCO data preparation and validation.
"""

import os
import json
import pickle
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports with fallback
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import array_to_img
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("Warning: TensorFlow not available. Some visualization features will be limited.")
    TENSORFLOW_AVAILABLE = False
    tf = None
    array_to_img = None

# Matplotlib imports with fallback
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print("Warning: Matplotlib not available. Visualization features will be disabled.")
    MATPLOTLIB_AVAILABLE = False
    plt = None


def load_processed_data(output_dir):
    """
    Load all processed data from the output directory.
    
    Args:
        output_dir (str): Directory containing processed data
        
    Returns:
        dict: Dictionary containing all loaded data
    """
    print(f"Loading processed data from {output_dir}...")
    
    # Load tokenizer
    with open(os.path.join(output_dir, 'tokenizer.pickle'), 'rb') as f:
        tokenizer = pickle.load(f)
    
    # Load cleaned captions
    with open(os.path.join(output_dir, 'cleaned_captions.json'), 'r', encoding='utf-8') as f:
        cleaned_captions = json.load(f)
    
    # Load padded sequences
    padded_sequences = np.load(os.path.join(output_dir, 'padded_sequences.npy'))
    
    # Load image IDs
    with open(os.path.join(output_dir, 'image_ids.json'), 'r') as f:
        image_ids = json.load(f)
    
    # Load processed images
    images_path = os.path.join(output_dir, 'processed_images.npy')
    if os.path.exists(images_path):
        processed_images = np.load(images_path)
    else:
        processed_images = None
        print("Warning: processed_images.npy not found")
    
    # Load metadata
    with open(os.path.join(output_dir, 'metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    print("Data loaded successfully!")
    print(f"  • Tokenizer vocabulary size: {len(tokenizer.word_index) + 1}")
    print(f"  • Padded sequences shape: {padded_sequences.shape}")
    if processed_images is not None:
        print(f"  • Processed images shape: {processed_images.shape}")
    
    return {
        'tokenizer': tokenizer,
        'cleaned_captions': cleaned_captions,
        'padded_sequences': padded_sequences,
        'image_ids': image_ids,
        'processed_images': processed_images,
        'metadata': metadata
    }


def visualize_sample_data(processed_images, image_ids, cleaned_captions, tokenizer, num_samples=5):
    """
    Visualize sample processed images with their captions.
    
    Args:
        processed_images (numpy.ndarray): Array of processed images
        image_ids (list): List of image IDs
        cleaned_captions (dict): Dictionary of cleaned captions
        tokenizer: Fitted tokenizer
        num_samples (int): Number of samples to visualize
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Visualization skipped: Matplotlib not available")
        return
    
    if processed_images is None:
        print("Visualization skipped: No processed images available")
        return
    
    fig, axes = plt.subplots(1, num_samples, figsize=(20, 4))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        if i < len(processed_images):
            # Convert preprocessed image back to displayable format
            img = processed_images[i]
            
            # Check if this is dummy data (random values)
            if img.max() <= 1.0 and img.min() >= 0.0:
                # This might be dummy data, just display as is
                axes[i].imshow(img)
            else:
                # Try InceptionV3 preprocessing reversal
                try:
                    img = img + 1.0  # Add back the mean
                    img = np.clip(img, 0, 1)  # Clip to [0, 1] range
                    axes[i].imshow(img)
                except:
                    # Fallback to direct display
                    axes[i].imshow(img)
            
            axes[i].set_title(f"Image {image_ids[i]}")
            axes[i].axis('off')
            
            # Show a sample caption
            if image_ids[i] in cleaned_captions:
                sample_caption = cleaned_captions[image_ids[i]][0]
                axes[i].set_xlabel(sample_caption[:50] + "..." if len(sample_caption) > 50 else sample_caption, 
                                  fontsize=8, wrap=True)
    
    plt.tight_layout()
    plt.show()


def analyze_caption_statistics(cleaned_captions, tokenizer):
    """
    Analyze caption statistics and vocabulary.
    
    Args:
        cleaned_captions (dict): Dictionary of cleaned captions
        tokenizer: Fitted tokenizer
    """
    # Collect all captions
    all_captions = []
    for captions in cleaned_captions.values():
        all_captions.extend(captions)
    
    # Calculate statistics
    caption_lengths = [len(caption.split()) for caption in all_captions]
    
    print("Caption Statistics:")
    print(f"  • Total captions: {len(all_captions)}")
    print(f"  • Average length: {np.mean(caption_lengths):.2f} words")
    print(f"  • Min length: {min(caption_lengths)} words")
    print(f"  • Max length: {max(caption_lengths)} words")
    print(f"  • Vocabulary size: {len(tokenizer.word_index) + 1}")
    
    if not MATPLOTLIB_AVAILABLE:
        print("Visualization skipped: Matplotlib not available")
        return
    
    # Plot length distribution
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(caption_lengths, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Caption Length (words)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Caption Lengths')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(caption_lengths)
    plt.ylabel('Caption Length (words)')
    plt.title('Box Plot of Caption Lengths')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def validate_data_integrity(processed_data):
    """
    Validate the integrity of processed data.
    
    Args:
        processed_data (dict): Dictionary containing processed data
        
    Returns:
        bool: True if data is valid, False otherwise
    """
    print("Validating data integrity...")
    
    try:
        # Check if all required keys exist
        required_keys = ['tokenizer', 'cleaned_captions', 'padded_sequences', 
                        'image_ids', 'metadata']
        
        for key in required_keys:
            if key not in processed_data:
                print(f"❌ Missing key: {key}")
                return False
        
        # Check shapes and sizes
        tokenizer = processed_data['tokenizer']
        padded_sequences = processed_data['padded_sequences']
        image_ids = processed_data['image_ids']
        processed_images = processed_data.get('processed_images')
        metadata = processed_data['metadata']
        
        # Validate sequence lengths
        if len(padded_sequences) != len(image_ids):
            print(f"❌ Mismatch: {len(padded_sequences)} sequences vs {len(image_ids)} image IDs")
            return False
        
        # Validate image count (if images exist)
        if processed_images is not None:
            if len(processed_images) != metadata['num_images']:
                print(f"❌ Mismatch: {len(processed_images)} images vs {metadata['num_images']} in metadata")
                return False
        
        # Validate vocabulary size
        if len(tokenizer.word_index) + 1 != metadata['vocab_size']:
            print(f"❌ Mismatch: {len(tokenizer.word_index) + 1} vocab vs {metadata['vocab_size']} in metadata")
            return False
        
        # Validate image shapes (if images exist)
        if processed_images is not None:
            expected_shape = (metadata['num_images'],) + metadata['image_size'] + (3,)
            if processed_images.shape != expected_shape:
                print(f"❌ Image shape mismatch: {processed_images.shape} vs {expected_shape}")
                return False
        
        print("✅ Data integrity validation passed!")
        return True
        
    except Exception as e:
        print(f"❌ Validation error: {e}")
        return False


def create_data_summary(processed_data):
    """
    Create a comprehensive summary of the processed data.
    
    Args:
        processed_data (dict): Dictionary containing processed data
    """
    print("=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    
    metadata = processed_data['metadata']
    tokenizer = processed_data['tokenizer']
    
    print(f"\n📊 Dataset Statistics:")
    print(f"  • Total images: {metadata['num_images']}")
    print(f"  • Total captions: {metadata['num_captions']}")
    print(f"  • Vocabulary size: {metadata['vocab_size']}")
    print(f"  • Maximum caption length: {metadata['max_caption_length']}")
    print(f"  • Image size: {metadata['image_size']}")
    
    if 'note' in metadata:
        print(f"  • Note: {metadata['note']}")
    
    print(f"\n📁 Data Files:")
    print(f"  • tokenizer.pickle: Tokenizer with vocabulary")
    print(f"  • cleaned_captions.json: Cleaned caption text")
    print(f"  • padded_sequences.npy: Tokenized and padded sequences")
    print(f"  • image_ids.json: Image ID mapping")
    if processed_data['processed_images'] is not None:
        print(f"  • processed_images.npy: Preprocessed image arrays")
    print(f"  • metadata.json: Dataset metadata")
    
    print(f"\n🔧 Configuration:")
    for key, value in metadata.get('config', {}).items():
        print(f"  • {key}: {value}")
    
    print(f"\n✅ Data is ready for model training!")


if __name__ == "__main__":
    # Example usage
    output_dir = "processed_data"
    
    if os.path.exists(output_dir):
        # Load and validate data
        data = load_processed_data(output_dir)
        
        # Validate integrity
        if validate_data_integrity(data):
            # Create summary
            create_data_summary(data)
            
            # Analyze statistics
            analyze_caption_statistics(data['cleaned_captions'], data['tokenizer'])
            
            # Visualize samples
            visualize_sample_data(
                data['processed_images'], 
                data['image_ids'], 
                data['cleaned_captions'], 
                data['tokenizer']
            )
    else:
        print(f"Output directory {output_dir} not found. Run data_preparation.py first.") 