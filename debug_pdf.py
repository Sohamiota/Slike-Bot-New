import os
from pathlib import Path

def find_pdf_files():
    """Debug script to find PDF files in your project"""
    
    current_dir = Path.cwd()
    script_dir = Path(__file__).parent
    
    print(f"Current working directory: {current_dir}")
    print(f"Script directory: {script_dir}")
    print()
    pdf_files = []
    search_dirs = [current_dir, script_dir, script_dir.parent]
    
    for search_dir in search_dirs:
        print(f"Searching in: {search_dir}")
        try:
            for pdf_file in search_dir.glob("*.pdf"):
                pdf_files.append(pdf_file)
                print(f"  Found PDF: {pdf_file.name} at {pdf_file}")
        except Exception as e:
            print(f"  Error searching: {e}")
    
    print()
    if pdf_files:
        print("All PDF files found:")
        for pdf in pdf_files:
            print(f"  {pdf}")
    else:
        print("No PDF files found in searched directories")

    target_name = "Live Streaming Platform User Guide.pdf"
    print(f"\nLooking specifically for: {target_name}")
    
    possible_paths = [
        current_dir / target_name,
        script_dir / target_name,
        script_dir.parent / target_name,
    ]
    
    for path in possible_paths:
        exists = path.exists()
        print(f"  {path} - {'EXISTS' if exists else 'NOT FOUND'}")

if __name__ == "__main__":
    find_pdf_files()