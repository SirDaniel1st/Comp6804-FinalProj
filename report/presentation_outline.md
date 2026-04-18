# COMP6940 Final Presentation Outline
*(Target Audience Tone: Master's student explaining to Year 2 Undergraduates - Clear metaphors, gentle technical explanations)*

**Duration:** $\le$ 10 minutes
**Format:** Slide Deck + Recorded Video

## 1. The Big Idea: Weather Forecasting Meets Cricket (2 minutes)
*   **The Hook:** Imagine trying to predict the weather. You can look at historical patterns ("It usually rains in March"), or you can look at a live Doppler radar ("There's a storm cloud 5 miles away"). We are doing exactly this, but for CPL T20 Cricket.
*   **The Research Question:** How much of a cricket match's outcome is already decided *before* the coin toss, versus how much is decided by the live, chaotic action of the match itself? 
*   **Why the CPL?** Most research focuses on the IPL. We focused on the Caribbean because it has unique quirks—like the slow, spinning pitch at Providence or the short boundaries at Warner Park—that make predictions interesting.

## 2. Part 1: "The Climatology" (Before the Match) (3 minutes)
*   **The Goal:** Predict the winner using *only* information available before the first ball is bowled. This is our "Climatology" (the historical baseline).
*   **What Data Are We Using?** Static, historical stuff: How good is the team lately (we use a chess-like ranking called "Elo")? Do they have home-field advantage? Are they tired from traveling across islands?
*   **The Key Takeaway (The "Ceiling"):** Even with the best machine learning models, our pre-match accuracy maxed out around ~65%. We will explain that this isn't a failure of our code! T20 cricket is just inherently unpredictable (high variance). You can only know so much before the game actually starts.

## 3. Part 2: "The Nowcast" (During the Match) (3 minutes)
*   **The Goal:** Predict the winner *live*, updating our guess after every single ball of the second innings (the chase). This is our "Nowcast" (the live radar).
*   **How It Works:** We feed the live match state—runs required, wickets left, current run rate, and momentum—into models like XGBoost and LSTMs. (Briefly explain that LSTMs are special neural networks designed to understand timelines and sequences, just like understanding the sequence of balls in an over).
*   **Proving We're Good:** We didn't just test our model against random guessing; we tested it against the famous Duckworth-Lewis-Stern (DLS) method to prove it's actually smart. 
*   **Cool Visuals:** We will show "Wicket Cliffs"—graphs that show exactly how much a team's win probability plummets the second a star batsman gets out. 

## 4. The Grand Finale: Bringing It Together (2 minutes)
*   **The Headline Figure (The Crossover Plot):** This is the most important slide. We show a graph where time (balls bowled) moves left to right. On the far left (Ball 0), we plot our 65% pre-match accuracy. As the game starts, we plot a rising curve of our live in-match accuracy. 
*   **The "Aha!" Moment:** We pinpoint the exact over where the live model *crosses* the pre-match model. This visually proves exactly when historical stats become useless and live gameplay takes over.
*   **Wrapping Up:** We conclude that while history gives us a good baseline, T20 cricket is a game of live momentum. By borrowing techniques from meteorology, we can actually measure exactly *how much* information a single ball adds to predicting the winner.
