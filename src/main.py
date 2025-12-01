"""
RAG Pipeline CLI - Main Entry Point

Provides command-line interface for:
- Ingesting documents into the knowledge base
- Interactive querying with the RAG pipeline
- Demo queries showcasing the system

Usage:
    python main.py ingest      # Ingest sample data
    python main.py query       # Interactive mode
    python main.py demo        # Run demo queries
"""

import sys
import os
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from pipeline.rag_pipeline import RAGPipeline, RAGPipelineBuilder
from config.settings import get_settings
from utils.logger import get_logger
import argparse
from typing import Optional,List

logger = get_logger(__name__)


def ingest_sample_data() -> None:
    """
    Ingest sample documents into the knowledge base.
    
    Creates sample data files and loads them into the vector store
    via the RAG pipeline.
    """
    logger.info("Starting document ingestion...")
    
    try:
        from data.loader import create_sample_data, load_sample_data
        
        logger.info("Creating sample data files...")
        sample_files = create_sample_data()
        logger.info(f"Created {len(sample_files)} sample files")
        
        logger.info("Loading sample data into pipeline...")
        pipeline = RAGPipeline()
        
        # Load documents
        load_sample_data(pipeline)
        
        # Get knowledge base info
        kb_info = pipeline.get_knowledge_base_info()
        logger.info(f"Knowledge base info: {kb_info}")
        
        print("\n✓ Sample data ingested successfully!")
        print(f"  - Total chunks: {kb_info.get('total_chunks', 0)}")
        print(f"  - Vector store size: {kb_info.get('vector_store_size', 0)}")
        
    except Exception as e:
        logger.error(f"Error ingesting data: {str(e)}", exc_info=True)
        print(f"\n✗ Error ingesting data: {str(e)}")
        sys.exit(1)


def interactive_query() -> None:
    """
    Start interactive query mode.
    
    Allows user to enter queries and get responses from the RAG pipeline
    in a loop until 'quit' or 'exit' is entered.
    """
    logger.info("Starting interactive query mode...")
    
    try:
        pipeline = RAGPipeline()
        
        # Check if knowledge base is empty
        kb_info = pipeline.get_knowledge_base_info()
        if kb_info.get('total_chunks', 0) == 0:
            print("\n⚠ Knowledge base is empty. Please run 'ingest' first.")
            logger.warning("Knowledge base is empty")
            return
        
        print("\n" + "="*60)
        print("RAG Pipeline - Interactive Query Mode")
        print("="*60)
        print(f"Knowledge Base: {kb_info.get('total_chunks', 0)} chunks")
        print("Type 'quit' or 'exit' to leave\n")
        
        while True:
            try:
                # Get user query
                query = input("Query: ").strip()
                
                # Check for exit commands
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\nGoodbye!")
                    break
                
                if not query:
                    print("Please enter a query.\n")
                    continue
                
                print("\n🔍 Processing query...")
                
                # Execute query
                response = pipeline.query(query)
                
                # Display results
                print("\n" + "-"*60)
                print(f"Answer:\n{response.answer}")
                print("-"*60)
                
                if response.source_documents:
                    print(f"\n📚 Sources ({len(response.source_documents)}):")
                    for i, source in enumerate(response.source_documents, 1):
                        print(f"  {i}. {source.get('metadata', {}).get('filename', 'Unknown')}")
                
                print()
                
            except KeyboardInterrupt:
                print("\n\nQuery cancelled.")
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}", exc_info=True)
                print(f"✗ Error: {str(e)}\n")
    
    except Exception as e:
        logger.error(f"Error in interactive mode: {str(e)}", exc_info=True)
        print(f"\n✗ Error: {str(e)}")
        sys.exit(1)


def demo_queries() -> None:
    """
    Run predefined demo queries.
    
    Demonstrates the RAG pipeline with a set of sample queries
    and displays formatted results.
    """
    logger.info("Starting demo queries...")
    
    # Demo queries to run
    demo_queries_list = [
        "What is Python?",
        "How do you create a list in Python?",
        "What are the advantages of using Python?",
        "Explain the concept of object-oriented programming",
        "How do you handle errors in Python?"
    ]
    
    try:
        pipeline = RAGPipeline()
        
        # Check if knowledge base is empty
        kb_info = pipeline.get_knowledge_base_info()
        if kb_info.get('total_chunks', 0) == 0:
            print("\n⚠ Knowledge base is empty. Please run 'ingest' first.")
            logger.warning("Knowledge base is empty for demo")
            return
        
        print("\n" + "="*60)
        print("RAG Pipeline - Demo Queries")
        print("="*60)
        print(f"Knowledge Base: {kb_info.get('total_chunks', 0)} chunks\n")
        
        # Run each demo query
        for i, query in enumerate(demo_queries_list, 1):
            try:
                print(f"\n[Query {i}/{len(demo_queries_list)}] {query}")
                print("-"*60)
                
                response = pipeline.query(query)
                
                # Display answer
                answer_preview = response.answer[:200] + "..." if len(response.answer) > 200 else response.answer
                print(f"Answer: {answer_preview}\n")
                
                # Display sources
                if response.source_documents:
                    print(f"Sources: {len(response.source_documents)} document(s)")
                
            except Exception as e:
                logger.error(f"Error in demo query {i}: {str(e)}", exc_info=True)
                print(f"✗ Error: {str(e)}\n")
        
        print("\n" + "="*60)
        print("✓ Demo completed successfully!")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error in demo mode: {str(e)}", exc_info=True)
        print(f"\n✗ Error: {str(e)}")
        sys.exit(1)


def main() -> None:
    """
    Main entry point for the RAG Pipeline CLI.
    
    Parses command-line arguments and dispatches to appropriate handler.
    """
    parser = argparse.ArgumentParser(
        description="RAG Pipeline - Retrieve and Generate with your documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py ingest      # Ingest sample documents
  python main.py query       # Start interactive mode
  python main.py demo        # Run demo queries
  python main.py --help      # Show this help message
        """
    )
    
    parser.add_argument(
        "command",
        nargs="?",
        choices=["ingest", "query", "demo"],
        help="Command to execute"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Set logging level if verbose
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("Verbose logging enabled")
    
    # Display welcome message
    if not args.command:
        print("\n" + "="*60)
        print("Welcome to RAG Pipeline!")
        print("="*60)
        print("\nUsage: python main.py [command]")
        print("\nAvailable commands:")
        print("  ingest    - Ingest sample documents into knowledge base")
        print("  query     - Start interactive query mode")
        print("  demo      - Run demo queries")
        print("\nExample: python main.py ingest")
        print("="*60 + "\n")
        return
    
    # Dispatch to appropriate handler
    if args.command == "ingest":
        ingest_sample_data()
    elif args.command == "query":
        interactive_query()
    elif args.command == "demo":
        demo_queries()


if __name__ == "__main__":
    main()
