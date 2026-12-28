! A set of words, so that a name is found at once in the whole source of a program. LAPACK has 2,000 files whose names are looked for.
module driver_words
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: text
  implicit none
  private
  public :: word_set, add_word, add_words, has_word

  type :: word_set
    private
    type(text), allocatable :: place(:)              ! by hash, not allocated: free
    integer :: count = 0
  end type word_set

contains

  subroutine add_words(set, source)                  ! names and numbers, in lower case
    type(word_set), intent(inout) :: set
    character(len=*), intent(in) :: source
    integer :: i, first
    first = 0
    do i = 1, len(source)
      select case (source(i:i))
      case ('a':'z', '0':'9', '_')
        if (first == 0) first = i
      case default
        if (first > 0) call add_word(set, source(first:i - 1))
        first = 0
      end select
    end do
    if (first > 0) call add_word(set, source(first:))
  end subroutine add_words

  recursive subroutine add_word(set, word)
    type(word_set), intent(inout) :: set
    character(len=*), intent(in) :: word
    type(text), allocatable :: old(:)
    integer :: at, i
    if (.not. allocated(set%place)) allocate (set%place(1024))
    at = place_of(set, word)
    if (allocated(set%place(at)%s)) return
    set%place(at)%s = word
    set%count = set%count + 1
    if (2*set%count < size(set%place)) return
    call move_alloc(set%place, old)
    allocate (set%place(2*size(old)))
    set%count = 0
    do i = 1, size(old)
      if (allocated(old(i)%s)) call add_word(set, old(i)%s)
    end do
  end subroutine add_word

  function has_word(set, word) result(answer)
    type(word_set), intent(in) :: set
    character(len=*), intent(in) :: word
    logical :: answer
    answer = .false.
    if (allocated(set%place)) answer = allocated(set%place(place_of(set, word))%s)
  end function has_word

  function place_of(set, word) result(at)            ! of the word, or the free one for it
    type(word_set), intent(in) :: set
    character(len=*), intent(in) :: word
    integer :: at, i
    integer(int64) :: hash
    hash = 5381
    do i = 1, len(word)
      hash = iand(33*hash + iachar(word(i:i)), int(z'7fffffff', int64))
    end do
    at = int(modulo(hash, int(size(set%place), int64))) + 1
    do while (allocated(set%place(at)%s))
      if (len(set%place(at)%s) == len(word) .and. set%place(at)%s == word) return
      at = modulo(at, size(set%place)) + 1
    end do
  end function place_of

end module driver_words
