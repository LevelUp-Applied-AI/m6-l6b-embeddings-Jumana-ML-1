Dimensionality Reduction Technique:
For this visualization, I chose t-SNE (t-distributed Stochastic Neighbor Embedding). The reason for this choice is that t-SNE is specifically designed to preserve local structure in high-dimensional data. In our case, it ensures that words or articles that are semantically similar stay close to each other in the 2D plot, creating the distinct "islands" or clusters visible in the results.

Observations from Word Embeddings (GloVe):
The GloVe visualization shows very clear semantic separation.

Tightest Clusters: The "Countries" (purple) and "Sports" (blue) categories formed the most cohesive clusters. This reveals that GloVe has a very strong representation of geographical and athletic entities, likely because these words appear in very specific and consistent contexts.
Semantic Proximity: Interestingly, the "Business" (green) and "Technology" (orange) clusters are positioned relatively close to each other on the left side of the plot. This is logical as business news often overlaps with technology (e.g., market reports on tech companies).
Notable Words: Words like "computer" and "server" are almost overlapping, showing identical context usage, while "merger" (Business) is positioned slightly towards the center, reflecting its broader use in various corporate contexts.
Observations from Document Embeddings (DistilBERT):
The DistilBERT plot for BBC articles shows that the model can distinguish between topics even with a small sample of 20 articles.

Topical Separation: The "Sport" (orange) and "Tech" (green) articles are at opposite ends of the plot, showing they share very little semantic overlap.
The "Human" Factor: "Politics" (blue) and "Entertainment" (purple) are somewhat closer to each other compared to other categories. This might suggest that BBC articles in these categories share similar linguistic styles, perhaps focusing on "people" and "public figures," which DistilBERT’s contextual layers picked up.
Consistency: All 5 categories formed non-overlapping groups, validating that the DistilBERT representations are high-quality and reliable for downstream tasks like classification or recommendation.