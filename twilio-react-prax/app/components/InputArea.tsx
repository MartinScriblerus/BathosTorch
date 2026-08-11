import { useState } from "react";
import { InputAreaProps } from "../constants";


export default function InputArea(props: InputAreaProps) {
    const {currentText, handleText, getStory} = props;
    const [isFocused, setIsFocused] = useState(false);
    return (
        <div className="flex w-[100%] h-[8vh]">
            <textarea
                // type="text"
                placeholder={isFocused ? "" : "Type something here..."}
                onFocus={() => setIsFocused(true)}
                onBlur={() => setIsFocused(false)}
                value={currentText.length > 0 || isFocused ? currentText: "Please Enter Text"}
                onChange={(e) => handleText(e.target.value)}
            />
            <button 
                className="px-2"
                style={{
                    background: "teal", 
                    color: "rgba(255,255,255,.92)",
                    cursor: "pointer",
                    // fontSize: "12px" 
                }} onClick={() => getStory(currentText)}>
                Get Text
            </button>
        </div>
    )
}