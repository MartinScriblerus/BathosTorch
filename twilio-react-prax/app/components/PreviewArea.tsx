import { PreviewAreaProps } from "../constants";

export default function PreviewArea(props: PreviewAreaProps) {
    const {currentStory, updatePosts, currentUser, postsLength} = props;
    return (
        <div className="w-[100%] h-[28vh]">
            <h3>
                UserName is {currentUser ? currentUser.name : "No User!"}
            </h3>
            <p>
                {currentStory?.length > 0 ? currentStory : "Enter a prompt for a story!"}
            </p>
            <button  className="px-2"
            style={{
                background: "teal", 
                color: "rgba(255,255,255,.92)",
                cursor: "pointer",
                // fontSize: "12px" 
            }} 
            onClick={() => currentUser?.id && updatePosts({
                id: postsLength + 1,
                author_id: currentUser.id,
                text: currentStory,
                created_at: new Date(Date.now()),
                likes: 0,
            })}
        >
            Post Story
        </button>
        </div>
    )
}