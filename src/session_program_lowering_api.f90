module session_program_lowering
    use session_program_lowering_impl, only: lower_program_to_liric_exe, &
        lower_program_to_liric_object, link_objects_to_liric_exe
    implicit none
    private
    public :: lower_program_to_liric_exe
    public :: lower_program_to_liric_object
    public :: link_objects_to_liric_exe
end module session_program_lowering
