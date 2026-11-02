import json
import numpy as np

def process_biometric_data(filepath):
    # Load the JSON file (handles both your teammate's format and custom keys)
    with open(filepath, 'r') as file:
        data = json.load(file)
    
    # Check if events are under "events" or "records"
    events = data.get("events", data.get("records", []))
    
    if not events:
        raise ValueError("Invalid JSON format: No 'events' or 'records' array found.")
    
    # Step 1: Group raw events by their respective attempt number
    attempts_dict = {}
    for ev in events:
        att_num = ev.get("attempt", 1)
        if att_num not in attempts_dict:
            attempts_dict[att_num] = []
        attempts_dict[att_num].append(ev)
        
    all_attempts_features = []
    discarded_attempts_count = 0

    # Process each typing attempt independently
    for att_num, att_events in attempts_dict.items():
        
        # Defensive Feature: Check for Backspace
        has_backspace = any(e.get("key") == "Backspace" for e in att_events)
        if has_backspace:
            discarded_attempts_count += 1
            continue  # Skip corrupted attempts

        # Clean out structural keys like CapsLock or Shift
        filtered_events = [e for e in att_events if e.get("key") not in ["CapsLock", "Shift", "Control", "Alt"]]
        
        dwell_times = []
        ft_up_down = []
        ft_down_down = []
        ft_up_up = []
        
        press_tracker = {}
        last_press_time = None
        last_release_time = None
        
        for ev in filtered_events:
            action = ev.get("event")
            key_raw = ev.get("key", "")
            key = key_raw.lower() if isinstance(key_raw, str) else str(key_raw)
            timestamp = ev.get("timestamp")
            
            if action == "keydown":
                if last_press_time is not None:
                    ft_down_down.append(timestamp - last_press_time)
                if last_release_time is not None:
                    ft_up_down.append(timestamp - last_release_time)
                    
                press_tracker[key] = timestamp
                last_press_time = timestamp
                
            elif action == "keyup":
                if key in press_tracker:
                    dwell_times.append(timestamp - press_tracker[key])
                    del press_tracker[key]
                
                if last_release_time is not None:
                    ft_up_up.append(timestamp - last_release_time)
                    
                last_release_time = timestamp

        # Step 2: Outlier Filter Subroutine (Per Attempt Validation)
        def filter_outliers(data_list):
            if not data_list:
                return []
            arr = np.array(data_list)
            median = np.median(arr)
            std_dev = np.std(arr)
            
            cutoff = std_dev * 2
            lower_bound = median - cutoff
            upper_bound = median + cutoff
            
            clean_arr = arr[(arr >= lower_bound) & (arr <= upper_bound)]
            return clean_arr.tolist()

        c_dwell = filter_outliers(dwell_times)
        c_ud = filter_outliers(ft_up_down)
        c_dd = filter_outliers(ft_down_down)
        c_uu = filter_outliers(ft_up_up)
        
        # Ensure the attempt has valid averaged timings across all 4 features
        if c_dwell and c_ud and c_dd and c_uu:
            all_attempts_features.append([
                np.mean(c_dwell),
                np.mean(c_ud),
                np.mean(c_dd),
                np.mean(c_uu)
            ])
            
    # Step 3: Package into final 2D Mathematical Matrix Array (Nx4)
    final_2d_array = np.array(all_attempts_features, dtype=np.float64)
    
    print(f"Data Cleaning Report: Discarded {discarded_attempts_count} corrupted attempts containing backspaces.")
    return final_2d_array

if __name__ == "__main__":
    try:
        matrix_output = process_biometric_data("../data/data-acquisition.json")
        print("\n--- Pipeline Success ---")
        print(f"Matrix Structural Shape: {matrix_output.shape} (Total Rows, Columns)")
    except Exception as e:
        print(f"Error running pipeline: {e}")