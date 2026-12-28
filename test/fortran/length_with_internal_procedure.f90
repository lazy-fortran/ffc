! The length of an argument that an internal procedure uses too
module texts_and_hosts
  implicit none
contains
    subroutine host(res)
        character(len=6), intent(out) :: res
        character(len=6) :: s
        call inner()
        res = s
    contains
        subroutine inner()
            s = 'abc'
        end subroutine
    end subroutine
end module texts_and_hosts
program length_with_internal_procedure
  use texts_and_hosts
  implicit none
character(len=6) :: res
character(len=8), target :: tgt
character(len=:), pointer :: p
p => tgt
p = 'hello'
print *, tgt, len(p)
call host(res)
print *, res
end program length_with_internal_procedure
