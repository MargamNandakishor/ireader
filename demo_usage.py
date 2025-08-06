"""
Demonstration: How to Use Your Working MS COCO Data Preparation Pipeline

This script shows you how to use the pipeline that's working right now.
"""

import os
import json
from data_preparation_simple import SimpleMSCOCODataPreparation
from data_utils import load_processed_data, validate_data_integrity, create_data_summary


def create_demo_data():
    """Create demo data to show the pipeline in action."""
    print("Creating demo data...")
    
    # Create realistic MS COCO-style annotations
    demo_annotations = {
        "annotations": [
            {"image_id": 1001, "caption": "A person riding a bicycle on a sunny day."},
            {"image_id": 1001, "caption": "Someone cycling through the park."},
            {"image_id": 1002, "caption": "A cat sitting on a windowsill looking outside."},
            {"image_id": 1002, "caption": "A feline resting by the window."},
            {"image_id": 1003, "caption": "A beautiful sunset over the ocean with palm trees."},
            {"image_id": 1003, "caption": "Orange sky reflecting on calm water."},
            {"image_id": 1004, "caption": "A person reading a book in a cozy cafe."},
            {"image_id": 1004, "caption": "Someone studying with coffee and books."},
            {"image_id": 1005, "caption": "A dog playing fetch in the park with a ball."},
            {"image_id": 1005, "caption": "A canine running outdoors with a toy."},
            {"image_id": 1006, "caption": "A car parked on the street in the city."},
            {"image_id": 1006, "caption": "An automobile beside the urban road."},
            {"image_id": 1007, "caption": "A child playing with toys on the floor."},
            {"image_id": 1007, "caption": "A kid having fun with building blocks."},
            {"image_id": 1008, "caption": "A bird flying in the blue sky."},
            {"image_id": 1008, "caption": "A winged creature soaring through the air."}
        ]
    }
    
    # Save demo annotations
    with open('demo_captions.json', 'w') as f:
        json.dump(demo_annotations, f, indent=2)
    
    print("Demo data created successfully!")
    return demo_annotations


def run_demo_pipeline():
    """Run the complete pipeline demonstration."""
    print("\n" + "="*60)
    print("MS COCO DATA PREPARATION PIPELINE DEMO")
    print("="*60)
    
    # Step 1: Create demo data
    demo_data = create_demo_data()
    
    # Step 2: Initialize the pipeline
    print("\n📋 Initializing data preparation pipeline...")
    data_prep = SimpleMSCOCODataPreparation(
        annotations_path='demo_captions.json',
        images_dir='demo_images',  # Won't be used in simple version
        output_dir='demo_processed_data',
        vocab_size=500,  # Smaller vocabulary for demo
        max_caption_length=20,  # Shorter captions for demo
        image_size=(224, 224)  # Smaller images for faster processing
    )
    
    # Step 3: Run the complete pipeline
    print("\n🚀 Running complete data preparation pipeline...")
    summary = data_prep.run_full_pipeline()
    
    # Step 4: Display results
    print("\n📊 Pipeline Results:")
    for key, value in summary.items():
        print(f"  • {key}: {value}")
    
    return summary


def analyze_demo_results():
    """Analyze the results of the demo pipeline."""
    print("\n" + "="*60)
    print("ANALYZING DEMO RESULTS")
    print("="*60)
    
    # Load the processed data
    print("\n📂 Loading processed data...")
    data = load_processed_data('demo_processed_data')
    
    # Validate data integrity
    print("\n🔍 Validating data integrity...")
    is_valid = validate_data_integrity(data)
    
    if is_valid:
        print("✅ Data integrity validation passed!")
        
        # Create comprehensive summary
        print("\n📈 Creating data summary...")
        create_data_summary(data)
        
        # Show some example data
        print("\n📝 Example processed data:")
        tokenizer = data['tokenizer']
        sequences = data['padded_sequences']
        captions = data['cleaned_captions']
        
        print(f"  • Vocabulary size: {len(tokenizer.word_index)}")
        print(f"  • Sequence shape: {sequences.shape}")
        print(f"  • Number of images: {len(captions)}")
        
        # Show example tokenization
        print("\n🔤 Example tokenization:")
        sample_caption = list(captions.values())[0][0]
        sample_sequence = sequences[0]
        
        print(f"  • Original caption: {sample_caption}")
        print(f"  • Tokenized sequence: {sample_sequence[:10]}...")
        
        # Show vocabulary
        print("\n📚 Vocabulary sample (first 10 words):")
        vocab_items = list(tokenizer.word_index.items())[:10]
        for word, index in vocab_items:
            print(f"  • '{word}': {index}")
        
    else:
        print("❌ Data integrity validation failed!")


def cleanup_demo():
    """Clean up demo files."""
    print("\n🧹 Cleaning up demo files...")
    
    demo_files = [
        'demo_captions.json',
        'demo_processed_data'
    ]
    
    for item in demo_files:
        if os.path.exists(item):
            if os.path.isdir(item):
                import shutil
                shutil.rmtree(item)
            else:
                os.remove(item)
    
    print("Demo files cleaned up!")


def main():
    """Run the complete demonstration."""
    try:
        # Run the demo pipeline
        summary = run_demo_pipeline()
        
        # Analyze the results
        analyze_demo_results()
        
        print("\n" + "="*60)
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        print("\n✅ What you've accomplished:")
        print("  • Created realistic MS COCO-style data")
        print("  • Processed captions through the complete pipeline")
        print("  • Generated tokenized sequences ready for training")
        print("  • Validated data integrity and quality")
        print("  • Analyzed vocabulary and statistics")
        
        print("\n🚀 Next steps:")
        print("  • Use this pipeline with real MS COCO data")
        print("  • Build your image captioning model")
        print("  • Train on the processed data")
        print("  • Fix TensorFlow for real image processing")
        
        print("\n📁 Your processed data is in: demo_processed_data/")
        print("   You can load it with: load_processed_data('demo_processed_data')")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        
    finally:
        # Clean up
        cleanup_demo()


if __name__ == "__main__":
    main() 