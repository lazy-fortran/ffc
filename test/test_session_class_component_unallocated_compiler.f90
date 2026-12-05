! fo: dispatcher
module ffc_case_test_session_class_component_unallocated_compiler
    implicit none
    private
    public :: case_test_session_class_component_unallocated_compiler
    interface
        subroutine case_test_session_class_component_unallocated_compiler()
        end subroutine case_test_session_class_component_unallocated_compiler
    end interface
end module ffc_case_test_session_class_component_unallocated_compiler

subroutine case_test_session_class_component_unallocated_compiler()
    ! A class allocatable component of a fresh object is unallocated
    ! (F2023 9.7.1.3), whatever its declared type's default initialization.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program bug28'//nl// &
        '  implicit none'//nl// &
        '  type indx_map'//nl// &
        '  end type'//nl// &
        '  type desc_type'//nl// &
        '    integer, allocatable         :: matrix_data'//nl// &
        '    class(indx_map), allocatable :: indxmap'//nl// &
        '  end type'//nl// &
        '  type(desc_type) :: desc_a'//nl// &
        '  print *, allocated(desc_a%indxmap)'//nl// &
        '  call cdall(desc_a)'//nl// &
        'contains'//nl// &
        '  subroutine cdall(desc)'//nl// &
        '    type(desc_type), intent(out)  :: desc'//nl// &
        '    print *, allocated(desc%indxmap), allocated(desc%matrix_data)'//nl// &
        '  end subroutine cdall'//nl// &
        'end program'

    if (.not. expect_output_matches_gfortran(source, 'class_component_unallocated')) &
        error stop 1
    print *, 'PASS: class allocatable components start unallocated'
end subroutine case_test_session_class_component_unallocated_compiler
