"""
Simple test script for the MS COCO data preparation pipeline (without TensorFlow).

This script tests the basic functionality without requiring TensorFlow.
"""

import os
import json
import numpy as np
from data_preparation_simple import SimpleMSCOCODataPreparation


def create_test_data():
    """Create test data for pipeline validation."""
    print("Creating test data...")
    
    # Create test annotations
    test_annotations = {
        "annotations": [
            {"image_id": 1, "caption": "A red car parked on the street."},
            {"image_id": 1, "caption": "An automobile beside the road."},
            {"image_id": 2, "caption": "A cat sitting on a windowsill."},
            {"image_id": 2, "caption": "A feline resting by the window."},
            {"image_id": 3, "caption": "A beautiful sunset over the ocean."},
            {"image_id": 3, "caption": "Orange sky reflecting on water."},
            {"image_id": 4, "caption": "A person reading a book in a cafe."},
            {"image_id": 4, "caption": "Someone studying with coffee."},
            {"image_id": 5, "caption": "A dog playing in the park."},
            {"image_id": 5, "caption": "A canine running outdoors."}
        ]
    }
    
    # Save test annotations
    with open('test_captions.json', 'w') as f:
        json.dump(test_annotations, f, indent=2)
    
    print("Test data created successfully!")


def test_simple_pipeline():
    """Test the simple data preparation pipeline."""
    print("\nTesting simple data preparation pipeline...")
    
    # Initialize pipeline with test data
    data_prep = SimpleMSCOCODataPreparation(
        annotations_path='test_captions.json',
        images_dir='test_images',  # This won't be used in simple version
        output_dir='test_processed_data',
        vocab_size=100,
        max_caption_length=15,
        image_size=(224, 224)
    )
    
    try:
        # Test individual components
        print("\n1. Testing annotation loading...")
        captions_data = data_prep.load_annotations()
        assert len(captions_data) == 5, f"Expected 5 images, got {len(captions_data)}"
        print("✅ Annotation loading passed")
        
        print("\n2. Testing caption cleaning...")
        cleaned_captions = data_prep.clean_all_captions()
        assert len(cleaned_captions) == 5, f"Expected 5 cleaned images, got {len(cleaned_captions)}"
        
        # Check if start/end tokens are added
        sample_caption = list(cleaned_captions.values())[0][0]
        assert sample_caption.startswith("<start>"), "Caption should start with <start>"
        assert sample_caption.endswith("<end>"), "Caption should end with <end>"
        print("✅ Caption cleaning passed")
        
        print("\n3. Testing tokenizer preparation...")
        tokenizer = data_prep.prepare_tokenizer()
        assert tokenizer is not None, "Tokenizer should not be None"
        assert len(tokenizer.word_index) > 0, "Word index should not be empty"
        print("✅ Tokenizer preparation passed")
        
        print("\n4. Testing sequence tokenization and padding...")
        padded_sequences, image_ids_list = data_prep.tokenize_captions()
        assert len(padded_sequences) == 10, f"Expected 10 sequences, got {len(padded_sequences)}"
        assert padded_sequences.shape[1] == 15, f"Expected max length 15, got {padded_sequences.shape[1]}"
        print("✅ Sequence tokenization and padding passed")
        
        print("\n5. Testing dummy image creation...")
        processed_images, valid_image_ids, valid_caption_indices = data_prep.create_dummy_images(image_ids_list)
        assert len(processed_images) == 5, f"Expected 5 dummy images, got {len(processed_images)}"
        print("✅ Dummy image creation passed")
        
        print("\n6. Testing data saving...")
        data_prep.save_processed_data(padded_sequences, image_ids_list, processed_images, valid_caption_indices)
        
        # Check if files were created
        expected_files = ['tokenizer.pickle', 'cleaned_captions.json', 'padded_sequences.npy', 
                         'image_ids.json', 'processed_images.npy', 'metadata.json']
        
        for file in expected_files:
            file_path = os.path.join('test_processed_data', file)
            assert os.path.exists(file_path), f"File {file} was not created"
        
        print("✅ Data saving passed")
        
        print("\n7. Testing data loading...")
        # Test loading the saved data
        with open(os.path.join('test_processed_data', 'tokenizer.pickle'), 'rb') as f:
            import pickle
            loaded_tokenizer = pickle.load(f)
        
        with open(os.path.join('test_processed_data', 'cleaned_captions.json'), 'r') as f:
            loaded_captions = json.load(f)
        
        loaded_sequences = np.load(os.path.join('test_processed_data', 'padded_sequences.npy'))
        
        assert loaded_tokenizer is not None, "Tokenizer not found in loaded data"
        assert loaded_captions is not None, "Cleaned captions not found in loaded data"
        assert loaded_sequences is not None, "Padded sequences not found in loaded data"
        print("✅ Data loading passed")
        
        print("\n🎉 All tests passed! The simple pipeline is working correctly.")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        return False


def cleanup_test_data():
    """Clean up test files."""
    print("\nCleaning up test data...")
    
    test_files = [
        'test_captions.json',
        'test_processed_data'
    ]
    
    for item in test_files:
        if os.path.exists(item):
            if os.path.isdir(item):
                import shutil
                shutil.rmtree(item)
            else:
                os.remove(item)
    
    print("Test data cleaned up!")


def main():
    """Run the complete test suite."""
    print("MS COCO Data Preparation Pipeline - Simple Test Suite")
    print("=" * 50)
    
    try:
        # Create test data
        create_test_data()
        
        # Run tests
        success = test_simple_pipeline()
        
        if success:
            print("\n✅ All tests completed successfully!")
            print("The simple data preparation pipeline is working correctly.")
            print("\nNote: This version uses dummy images since TensorFlow is not available.")
            print("For real image processing, you need to:")
            print("1. Fix TensorFlow installation issues")
            print("2. Use the main data_preparation.py file")
        else:
            print("\n❌ Some tests failed. Please check the implementation.")
            
    except Exception as e:
        print(f"\n❌ Test suite failed: {e}")
        
    finally:
        # Clean up
        cleanup_test_data()


if __name__ == "__main__":
    main() 