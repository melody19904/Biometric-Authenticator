import json
import numpy as np

def process_biometric_data(filepath):
    # Load the local JSON file
    with open(filepath, 'r') as file:
        data = json.load(file)
    
    events = data["events"]
    
    # Step 1: Group raw events by their respective attempt number
    attempts_dict = {}
    for ev in events:
        att_num = ev["attempt"]
        if att_num not in attempts_dict:
            attempts_dict[att_num] = []
        attempts_dict[att_num].append(ev)
        
    all_attempts_features = []
    discarded_attempts_count = 0

    # Process each typing attempt independently
    for att_num, att_events in attempts_dict.items():
        
        # --- DEFENSIVE FEATURE: CHECK FOR BACKSPACE ---
        # If the user pressed Backspace during this attempt, throw the whole attempt away
        has_backspace = any(e["key"] == "Backspace" for e in att_events)
        if has_backspace:
            discarded_attempts_count += 1
            continue  # Skip the rest of this loop and move to the next attempt

        # Clean out structural keys like CapsLock so they don't break timing sequences
        ignored_keys = {"CapsLock", "Shift", "Enter", "Tab"}
        filtered_events = [e for e in att_events if e["key"] not in ignored_keys]

        
        dwell_times = []
        ft_up_down = []
        ft_down_down = []
        ft_up_up = []
        
        press_tracker = {}
        last_press_time = None
        last_release_time = None
        
        for ev in filtered_events:
            action = ev["event"]
            key = ev["key"].lower()  # Normalize case variants
            timestamp = ev["timestamp"]
            
            if action == "keydown":
                # Calculate flight metrics relative to the previous key sequence
                if last_press_time is not None:
                    ft_down_down.append(timestamp - last_press_time)
                if last_release_time is not None:
                    ft_up_down.append(timestamp - last_release_time)
                    
                press_tracker[key] = timestamp
                last_press_time = timestamp
                
            elif action == "keyup":
                if key in press_tracker:
                    # Dwell Time calculation
                    dwell_times.append(timestamp - press_tracker[key])
                    del press_tracker[key]
                
                if last_release_time is not None:
                    ft_up_up.append(timestamp - last_release_time)
                    
                last_release_time = timestamp

        # Step 2: Pair all 4 timings FIRST so every keystroke's numbers stay locked together
        min_len = min(len(dwell_times), len(ft_up_down), len(ft_down_down), len(ft_up_up))
        paired_rows = []
        for i in range(min_len):
            paired_rows.append([
                dwell_times[i],
                ft_up_down[i],
                ft_down_down[i],
                ft_up_up[i]
            ])

        # Filter outliers across WHOLE PAIRS (Rows) so columns never shift
        if paired_rows:
            arr = np.array(paired_rows)
            medians = np.median(arr, axis=0)
            std_devs = np.std(arr, axis=0)
            
            # Bound limit rule: Discard any row with a value past 2 standard deviations from median(~95 % humans standard deviation fall within 2 std devs)
            cutoff = std_devs * 2
            lower_bound = medians - cutoff
            upper_bound = medians + cutoff
            
            # Keep the row ONLY if all 4 numbers in that row are within bounds
            # Keep row ONLY if within 2 std_devs AND under 2000ms
            good_rows = arr[np.all((arr >= lower_bound) & (arr <= upper_bound) & (arr <= 2000), axis=1)]

            
            for row in good_rows:
                all_attempts_features.append(row.tolist())
            
    # Step 3: Package into final 2D Mathematical Matrix Array
    final_2d_array = np.array(all_attempts_features)
    
    print(f"Data Cleaning Report: Discarded {discarded_attempts_count} corrupted attempts containing backspaces.")
    return final_2d_array

# Execute the pipeline script
if __name__ == "__main__":
    try:
        matrix_output = process_biometric_data("data-acquisition.json")
        print("\n--- Pipeline Success ---")
        print(f"Matrix Structural Shape: {matrix_output.shape} (Total Rows, Columns)")
        
        # Tell NumPy not to truncate the output print statement
        np.set_printoptions(threshold=np.inf) 
        
        print("\nComplete Filtered Mathematical Feature Matrix:")
        print(matrix_output)

    except FileNotFoundError:
        print("Please ensure your dataset is named 'data-acquisition.json' inside this directory.")
